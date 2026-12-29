// SPDX-License-Identifier: GPL-2.0-only
// LPLI-SLAM mapping tree extension, 2026-12-29.
// Included by ikd_Tree.cpp. All five candidates remain under nearest_epoch
// until materialization, so no pointer can outlive its source node.
template<class PointType>
struct KD_TREE<PointType>::FiveSearch {
    struct Entry {
        const PointType* p;
        float d;
        bool less(const Entry& other) const {
            if (std::fabs(d-other.d) < 1e-10) return p->x < other.p->x;
            return d < other.d;
        }
    };
    KD_TREE& tree;
    const PointType& src;
    Entry heap[5];
    int n = 0;
    float outside2 = INFINITY;
    FiveSearch(KD_TREE& t, const PointType& p) : tree(t), src(p) {}

    // Same pop then float-up sequence as the general heap, including ties.
    inline void pop() {
        const Entry item = heap[--n];
        int i=0;
        for (int l=1; l<n; l=i*2+1) {
            if (l+1<n && heap[l].less(heap[l+1])) ++l;
            if (!item.less(heap[l])) break;
            heap[i]=heap[l];
            i=l;
        }
        heap[i]=item;
    }
    // Only scan_five needs a bound for a later query. The ordinary
    // nearest-five path keeps no per-candidate or subtree bounds.
    template<bool TrackBound>
    inline void offer(const PointType& p) {
        const float dx=src.x-p.x, dy=src.y-p.y, dz=src.z-p.z;
        const float d=dx*dx+dy*dy+dz*dz;
        if (!(d<=INFINITY)) {
            if constexpr (TrackBound) outside2=0;
            return;
        }
        if (n==5) {
            if (!(d<heap[0].d)) {
                if constexpr (TrackBound) outside2=std::min(outside2,d);
                return;
            }
            if constexpr (TrackBound) outside2=std::min(outside2,heap[0].d);
            pop();
        }
        const Entry item{&p,d};
        int i=n++;
        while(i>0) {
            const int up=(i-1)/2;
            if (!heap[up].less(item)) break;
            heap[i]=heap[up];
            i=up;
        }
        heap[i]=item;
    }
    static inline float gap(float v, const float* bounds) {
        return std::max(0.f,std::max(bounds[0]-v,v-bounds[1]));
    }
    inline float box(const KD_TREE_NODE* node) const {
        if (!node) return INFINITY;
        const float x=gap(src.x,node->node_range_x);
        const float y=gap(src.y,node->node_range_y);
        const float z=gap(src.z,node->node_range_z);
        return x*x+y*y+z*z;
    }
    template<bool TrackBound>
    void visit(KD_TREE_NODE* node) {
        if (!node || node->tree_deleted) return;
        if (node->need_push_down_to_left || node->need_push_down_to_right) {
            pthread_mutex_lock(&node->push_down_mutex_lock);
            tree.Push_Down(node);
            pthread_mutex_unlock(&node->push_down_mutex_lock);
        }
        if (!node->point_deleted) offer<TrackBound>(node->point);
        KD_TREE_NODE* a=node->left_son_ptr;
        KD_TREE_NODE* b=node->right_son_ptr;
        // The original unbounded traversal visits the nearer box first,
        // with left priority at equality, and tests the far one again.
        float da=box(a), db=box(b);
        if (db<da) { std::swap(a,b); std::swap(da,db); }
        if (a && (n<5 || da<heap[0].d)) visit<TrackBound>(a);
        else if constexpr (TrackBound) outside2=std::min(outside2,da);
        if (b && (n<5 || db<heap[0].d)) visit<TrackBound>(b);
        else if constexpr (TrackBound) outside2=std::min(outside2,db);
    }
    template<bool TrackBound = false>
    void run(PointVector& pts, vector<float>& dist) {
        std::shared_lock<std::shared_mutex> guard(tree.nearest_epoch);
        visit<TrackBound>(tree.Root_Node);
        pts.resize(n); dist.resize(n);
        while(n) {
            pts[n-1]=*heap[0].p;
            dist[n-1]=heap[0].d;
            pop();
        }
    }
};


// Only within an unchanged scan/map transaction. Every point outside the
// old five was either evicted, rejected, or in one of the pruned subtrees.
// The minimum such lower bound, minus the query displacement, bounds every
// outside distance now. If uncertain (including ties), repeat exact search.
// The certificate contains no node addresses. Rebuild may change topology.
template<class P>
bool KD_TREE<P>::scan_five(const P& p, PointVector& pts, vector<float>& dist, ScanBound& c) {
    if (c.outside2>0 && std::isfinite(c.outside2) && pts.size()==5) {
        const float x=p.x-c.x, y=p.y-c.y, z=p.z-c.z;
        const float limit=std::sqrt(c.outside2);
        const float slack=2.e-5f*(1.f+limit);
        const float radius=limit-std::sqrt(x*x+y*y+z*z)-slack;
        if (radius>0) {
            unsigned order[5]={0,1,2,3,4};
            float d[5];
            bool ok=true;
            for(unsigned i=0;i<5;i++){
                const float a=p.x-pts[i].x,b=p.y-pts[i].y,h=p.z-pts[i].z;
                d[i]=a*a+b*b+h*h;
                if(!(d[i]<radius*radius)) { ok=false;break; }
                unsigned j=i;
                while(j && d[order[j-1]]>d[i]) { order[j]=order[j-1]; --j; }
                order[j]=i;
            }
            if(ok) for(int i=1;i<5;i++) if(d[order[i]]-d[order[i-1]]<=1.e-9f)ok=false;
            if(ok) {
                dist.resize(5);
                P tmp[5];
                for (int i=0;i<5;i++){tmp[i]=pts[order[i]];dist[i]=d[order[i]];}
                std::copy_n(tmp,5,pts.begin());
                c.outside2=0;  // allow only one reuse per complete search
                return true;
            }
        }
    }
    FiveSearch search(*this,p);
    search.template run<true>(pts,dist);
    c={p.x,p.y,p.z,pts.size()==5 ? search.outside2 : 0.f};
    return false;
}
