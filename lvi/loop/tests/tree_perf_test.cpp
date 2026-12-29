// Compare both optimized five-neighbor paths with the generic search and
// exhaustive distances. All coordinates are dyadic so equality is exact.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <future>
#include <thread>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <type_traits>
#include <vector>
#include <ikd-Tree/ikd_Tree.h>

namespace {
using Point = pcl::PointXYZINormal;
using Tree = KD_TREE<Point>;
using Cloud = Tree::PointVector;
using Node = Tree::KD_TREE_NODE;
static_assert(std::is_same_v<decltype(Node::need_push_down_to_left), std::atomic<bool>>);
static_assert(std::is_same_v<decltype(Node::need_push_down_to_right), std::atomic<bool>>);

Point point(float x, float y = 0, float z = 0) {
    Point p{};
    p.x = x;
    p.y = y;
    p.z = z;
    return p;
}

void check(Tree& tree, const Cloud& cloud, int phase) {
    Tree::ScanBound bound{};
    Cloud cached, plain, ref;
    std::vector<float> cached_d, plain_d, ref_d;
    auto query = [&](const Point& q) {
        // A finite radius covering the entire cloud selects the generic heap.
        tree.Nearest_Search(q, 5, ref, ref_d, 1000.f);
        tree.Nearest_Search(q, 5, plain, plain_d);
        const bool reused = tree.scan_five(q, cached, cached_d, bound);
        std::vector<float> all;
        for (const Point& p : cloud) {
            const float x = q.x - p.x, y = q.y - p.y, z = q.z - p.z;
            all.push_back(x*x + y*y + z*z);
        }
        const auto n = std::min<std::size_t>(5, all.size());
        std::partial_sort(all.begin(), all.begin() + n, all.end());
        all.resize(n);
        if (ref.size() != n || plain.size() != n || cached.size() != n ||
            ref_d != all || plain_d != all || cached_d != all)
            throw std::runtime_error("nearest-five distance mismatch");
        for (std::size_t i = 0; i < n; ++i) {
            const auto matches = [&](const Point& p) {
                return p.x == ref[i].x && p.y == ref[i].y &&
                       p.z == ref[i].z && p.intensity == ref[i].intensity;
            };
            if (!matches(plain[i]) || !matches(cached[i]))
                throw std::runtime_error("nearest-five order or payload mismatch");
        }
        return reused;
    };
    if (query(point(0)))
        throw std::runtime_error("new scan reused old candidates");
    if (cloud.empty()) return;
    // Unique ranks at the origin. A short displacement permits one reuse.
    if (!query(point(.125f)) || query(point(.125f)))
        throw std::runtime_error("single-use bound violated");
    if (query(point(5)) || query(point(5)))
        throw std::runtime_error("reused after a large move or on tied ranks");
    for (int i = 0; i < 192; ++i) {
        const int j = i + phase;
        const auto q = point(20 + (j % 43) / 8.f, (j % 17 - 8) / 4.f,
                             (j % 25 - 12) / 4.f);
        query(q);
        query(q);
    }
}

// Mutate only between parallel read phases. A full deletion followed by a
// restore leaves both children lazily deleted until the first traversal.
void checkLazyPropagation(Tree& tree, const Cloud& cloud) {
    std::vector<BoxPointType> boxes{BoxPointType{{-64.f,-64.f,-64.f},{64.f,64.f,64.f}}};
    for (int round = 0; round < 16; ++round) {
        const Point q = round % 2 ? point(27, 2, 3) : point(0);
        Cloud ref;
        std::vector<float> ref_d;
        tree.Nearest_Search(q, 5, ref, ref_d, 1000.f);
        if (tree.Delete_Point_Boxes(boxes) != static_cast<int>(cloud.size()))
            throw std::runtime_error("whole-tree delete failed");
        tree.Add_Point_Boxes(boxes);
        auto* root = tree.Root_Node;
        if (!root->need_push_down_to_left || !root->need_push_down_to_right ||
            !root->left_son_ptr->tree_deleted || !root->right_son_ptr->tree_deleted)
            throw std::runtime_error("lazy propagation was not armed");
        const auto read = [&](bool generic) {
            Cloud pts;
            std::vector<float> d;
            if (generic) tree.Nearest_Search(q, 5, pts, d, 1000.f);
            else if (round & 2) tree.Nearest_Search(q, 5, pts, d);
            else {
                Tree::ScanBound bound{};
                tree.scan_five(q, pts, d, bound);
            }
            if (d != ref_d || pts.size() != 5 || ref.size() != 5)
                throw std::runtime_error("lazy restore changed distances");
            for (std::size_t i = 0; i < 5; ++i)
                if (pts[i].intensity != ref[i].intensity)
                    throw std::runtime_error("lazy restore changed neighbor order");
        };
        std::promise<void> ready, start;
        auto armed = ready.get_future();
        auto go = start.get_future();
        auto worker = std::async(std::launch::async, [&] {
            ready.set_value();
            go.wait();
            read(true);
        });
        armed.wait();
        start.set_value();
        read(false);
        worker.get();
        if (root->need_push_down_to_left || root->need_push_down_to_right ||
            root->left_son_ptr->tree_deleted || root->right_son_ptr->tree_deleted)
            throw std::runtime_error("lazy child publication incomplete");
    }
}
// Exceed the old one-million-entry ring without draining it. Use the actual
// aligned journal type, so a wrapped or reordered record fails the comparison.
void checkJournal() {
    Tree::MANUAL_Q queue;
    constexpr int count = 1000000 + 257;
    for (int i = 0; i < count; ++i) {
        Tree::Operation_Logger_Type write{};
        write.point.x = static_cast<float>(i);
        write.op = ADD_POINT;
        queue.push(write);
    }
    for (int i = 0; i < count; ++i) {
        if (queue.empty() || queue.front().op != ADD_POINT ||
            queue.front().point.x != static_cast<float>(i))
            throw std::runtime_error("journal lost or reordered a write");
        queue.pop();
    }
    if (!queue.empty()) throw std::runtime_error("duplicate journal entry");
}

// Deleting the median invalidates the root but no descendants. With a zero
// deletion threshold this requests a background rebuild of the entire tree.
// Interleave ordered insertions with the snapshot, replay and handoff.
void checkRebuild(bool waitForSwap) {
    auto tree = std::make_unique<Tree>(0.f, 1.f);
    constexpr int n = 8191, added = 2048;
    Cloud original;
    for (int i = 0; i < n; ++i) original.push_back(point(i));
    tree->Build(original);
    const float mid = n / 2;
    std::vector<BoxPointType> box{BoxPointType{{mid-.25f,-1.f,-1.f},{mid+.25f,1.f,1.f}}};
    {
        auto epoch = tree->hold_insertion_batch();
        if (tree->Delete_Point_Boxes(box) != 1 || !tree->Root_Node->point_deleted)
            throw std::runtime_error("rebuild setup failed");
    }
    Cloud writes;
    for (int i = 0; i < added; ++i) writes.push_back(point(.5f + (17*i)%n));
    for (int i = 0; i < added; i += 128) {
        std::this_thread::yield();
        Cloud batch(writes.begin() + i, writes.begin() + i + 128);
        auto epoch = tree->hold_insertion_batch();
        tree->Add_Points(batch, false);
    }
    // Normal destruction must join the worker even if it is still rebuilding.
    if (!waitForSwap) return;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    for (;;) {
        {
            auto epoch = tree->hold_insertion_batch();
            if (!tree->Root_Node->point_deleted) {
                if (tree->Root_Node->TreeSize != n - 1 + added)
                    throw std::runtime_error("rebuilt tree size mismatch");
                break;
            }
        }
        if (std::chrono::steady_clock::now() >= deadline)
            throw std::runtime_error("background rebuild did not finish");
        std::this_thread::yield();
    }
    Cloud neighbors;
    std::vector<float> distances;
    for (const Point& p : writes) {
        tree->Nearest_Search(p, 5, neighbors, distances);
        if (distances.size() != 5 || distances.front() != 0.f)
            throw std::runtime_error("missing insertion after rebuild");
    }
    tree->Nearest_Search(point(mid), 5, neighbors, distances);
    if (distances.size() != 5 || distances.front() == 0.f)
        throw std::runtime_error("deleted point resurrected after rebuild");
}
}  // namespace

int main() {
    checkJournal();
    checkRebuild(true);
    for (int i = 0; i < 3; ++i) checkRebuild(false);
    auto tree = std::make_unique<Tree>();
    Cloud cloud;
    check(*tree, cloud, 0);
    for (int x = 1; x <= 9; ++x) cloud.push_back(point(x));
    for (int x = 20; x < 26; ++x)
        for (int y = -2; y <= 2; ++y)
            for (int z = -3; z <= 3; ++z)
                cloud.push_back(point(x, y, z));
    for (std::size_t i = 0; i < cloud.size(); ++i)
        cloud[i].intensity = static_cast<float>(i);
    tree->Build(cloud);
    checkLazyPropagation(*tree, cloud);
    auto worker = std::async(std::launch::async, [&] { check(*tree, cloud, 73); });
    check(*tree, cloud, 0);
    worker.get();
    std::cout << "PASS: exact nearest five, tie order, single reuse, lazy restore, parallel readers, journal, rebuild and shutdown\n";
}
