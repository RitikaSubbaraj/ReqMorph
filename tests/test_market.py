from reqmorph.market import MarketDataFeed


def test_copper_feed_uses_real_data_and_is_reproducible():
    feed_a = MarketDataFeed("electronics_subassembly", window=8, seed=42)
    feed_b = MarketDataFeed("electronics_subassembly", window=8, seed=42)
    assert feed_a.current() == feed_b.current()
    assert feed_a.current().source == "real:copper"


def test_macro_feed_used_for_packaging():
    feed = MarketDataFeed("packaging", window=8, seed=1)
    assert feed.current().source == "real:macro"


def test_step_advances_tick_and_stops_at_window_end():
    feed = MarketDataFeed("electronics_subassembly", window=4, seed=7)
    ticks = [feed.current().tick]
    for _ in range(10):
        ticks.append(feed.step().tick)
    assert ticks[-1] == 3  # clamps at window-1, doesn't run off the end
    assert ticks == sorted(ticks)


def test_baseline_index_starts_at_one():
    feed = MarketDataFeed("specialty_materials", window=6, seed=3)
    assert feed.current().cost_index == 1.0
