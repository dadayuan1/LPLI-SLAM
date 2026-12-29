// Check the production admission rule with a synthetic steady clock.
#include "lvi_v9c2c4_visual_timeline.hpp"
#include <cassert>
#include <iostream>

using namespace std::chrono_literals;
using namespace lvi_v9c2c4;

int main() {
    const auto first = ReadyTime{} + 1s;
    const auto window = 40ms;
    const auto deadline = first + window;
    const auto tick = ReadyTime::duration{1};
    assert(decide({}, {}, deadline, window) == Decision::wait);
    assert(decide(first, first, first, window) == Decision::joint);
    for (bool lidar_first : {true, false}) {
        const auto timeout = lidar_first ? Decision::lidar : Decision::visual;
        const auto check = [&](std::optional<ReadyTime> second, ReadyTime now) {
            return lidar_first ? decide(first, second, now, window)
                               : decide(second, first, now, window);
        };
        assert(check({}, deadline - tick) == Decision::wait);
        assert(check({}, deadline) == timeout);
        assert(check({}, deadline + tick) == timeout);
        // The second observation releases the update immediately, even after
        // the former 8 ms and 23 ms thresholds.
        for (auto delay : {1ms, 12ms, 30ms, 40ms})
            assert(check(first + delay, first + delay) == Decision::joint);
        // If the scheduler runs late, compare the recorded readiness times.
        assert(check(deadline, deadline + 5ms) == Decision::joint);
        assert(check(deadline + tick, deadline + 5ms) == timeout);
    }

    // An observation from a different exposure cannot release this scan.
    Timeline timeline;
    Visual visual;
    visual.payload = std::make_shared<int>(1);
    visual.stamp_ns = 200;
    visual.arrived = first + 3ms;
    assert(timeline.push(visual));
    assert(decide(first, timeline.arrival(100), first + 3ms, window) == Decision::wait);
    visual.stamp_ns = 100;
    visual.arrived = first + 18ms;
    assert(timeline.push(visual));
    assert(decide(first, timeline.arrival(100), first + 18ms, window) == Decision::joint);
    const auto batch = timeline.advance(100);
    assert(batch.ready.size() == 1 && batch.ready.front().stamp_ns == 100);
    assert(timeline.hasPending(200));
    std::cout << "PASS symmetric 40 ms fusion window and immediate joint update\n";
}
