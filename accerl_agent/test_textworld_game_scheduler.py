"""CPU coverage for epoch allocation shared by asynchronous rollout workers."""

from __future__ import annotations

import heapq
import random
import unittest
from collections import Counter, defaultdict

from accerl_agent.textworld_game_scheduler import ShuffledGameQueue


class ShuffledGameQueueTests(unittest.TestCase):
    def setUp(self) -> None:
        self.games = [f"game-{index:03d}.z8" for index in range(400)]

    def test_400_games_are_allocated_once_in_each_epoch(self):
        queue = ShuffledGameQueue(self.games, seed=42)
        for epoch in range(1, 4):
            batches = [queue.get_batch(8) for _ in range(50)]
            self.assertTrue(all(len(batch) == len(set(batch)) == 8 for batch in batches))
            self.assertEqual(Counter(game for batch in batches for game in batch), Counter(self.games))
            self.assertEqual(queue.epoch, epoch)
            self.assertEqual(queue.dispatched, epoch * 400)

    def test_15_workers_can_claim_work_in_completion_order(self):
        queue = ShuffledGameQueue(self.games, seed=42)
        durations = random.Random(19)
        arrivals = [(0.0, worker) for worker in range(15)]
        heapq.heapify(arrivals)
        epochs = defaultdict(list)
        worker_batches = Counter()
        while queue.dispatched < 1200:
            when, worker = heapq.heappop(arrivals)
            batch = queue.get_batch(8)
            epochs[queue.epoch].extend(batch)
            worker_batches[worker] += 1
            self.assertEqual(len(batch), len(set(batch)))
            # Uneven episode durations make workers request their next batch
            # independently instead of advancing through synchronized waves.
            heapq.heappush(arrivals, (when + durations.uniform(0.2, 4.0), worker))
        self.assertEqual(set(worker_batches), set(range(15)))
        self.assertGreater(len(set(worker_batches.values())), 1)
        self.assertEqual(set(epochs), {1, 2, 3})
        for games in epochs.values():
            self.assertEqual(Counter(games), Counter(self.games))

    def test_epoch_tail_is_partial_and_no_games_are_dropped(self):
        queue = ShuffledGameQueue(self.games, seed=42)
        first = queue.get_batch(192)
        second = queue.get_batch(192)
        tail = queue.get_batch(192)
        self.assertEqual([len(first), len(second), len(tail)], [192, 192, 16])
        self.assertEqual(queue.epoch, 1)
        self.assertEqual(Counter(first + second + tail), Counter(self.games))
        self.assertEqual(queue.dispatched, 400)
        following = queue.get_batch(192)
        self.assertEqual(len(following), 192)
        self.assertEqual(len(set(following)), 192)
        self.assertEqual(queue.epoch, 2)
        self.assertEqual(queue.dispatched, 592)

    def test_small_pool_never_pads_batch_with_repeated_games(self):
        for pool in (["one.z8"], ["one.z8", "two.z8", "three.z8"]):
            with self.subTest(pool=pool):
                queue = ShuffledGameQueue(pool, seed=42)
                for epoch in range(1, 5):
                    batch = queue.get_batch(8)
                    self.assertEqual(Counter(batch), Counter(pool))
                    self.assertEqual(queue.epoch, epoch)

    def test_seed_controls_all_epochs_and_initial_epoch_is_shuffled(self):
        first = ShuffledGameQueue(self.games, seed=42)
        second = ShuffledGameQueue(self.games, seed=42)
        third = ShuffledGameQueue(self.games, seed=43)
        epoch_one = first.get_batch(400)
        self.assertEqual(epoch_one, second.get_batch(400))
        self.assertNotEqual(epoch_one, self.games)
        self.assertNotEqual(epoch_one, third.get_batch(400))
        epoch_two = first.get_batch(400)
        self.assertEqual(epoch_two, second.get_batch(400))
        self.assertNotEqual(epoch_one, epoch_two)

    def test_worker_arrival_order_does_not_change_allocation_sequence(self):
        round_robin = ShuffledGameQueue(self.games, seed=42)
        asynchronous = ShuffledGameQueue(self.games, seed=42)
        worker_order = list(range(15)) * 10
        shuffled_order = worker_order.copy()
        random.Random(23).shuffle(shuffled_order)
        expected = [(worker, round_robin.get_batch(8)) for worker in worker_order]
        actual = [(worker, asynchronous.get_batch(8)) for worker in shuffled_order]
        self.assertNotEqual([worker for worker, _ in expected], [worker for worker, _ in actual])
        self.assertEqual([batch for _, batch in expected], [batch for _, batch in actual])

    def test_claim_sizes_do_not_change_flattened_allocation_order(self):
        reference = ShuffledGameQueue(self.games, seed=42)
        varied = ShuffledGameQueue(self.games, seed=42)
        expected = reference.get_batch(400)
        actual = []
        sizes = iter([1, 8, 3, 192, 5, 300])
        while len(actual) < 400:
            batch = varied.get_batch(next(sizes))
            self.assertEqual(varied.epoch, 1)
            actual.extend(batch)
        self.assertEqual(actual, expected)

    def test_global_random_state_is_unchanged(self):
        before = random.getstate()
        queue = ShuffledGameQueue(self.games, seed=42)
        for _ in range(3):
            queue.get_batch(400)
        self.assertEqual(before, random.getstate())

    def test_input_sequence_is_copied(self):
        games = ["one.z8", "two.z8"]
        queue = ShuffledGameQueue(games, seed=42)
        games.append("three.z8")
        self.assertEqual(Counter(queue.get_batch(8)), Counter(["one.z8", "two.z8"]))

    def test_empty_duplicate_and_invalid_game_pools_are_rejected(self):
        for games in ([], ["one.z8", "one.z8"], "one.z8", [""], [None]):
            with self.subTest(games=games), self.assertRaises(ValueError):
                ShuffledGameQueue(games, seed=42)

    def test_invalid_batch_size_does_not_consume_games(self):
        queue = ShuffledGameQueue(self.games, seed=42)
        for size in (0, -1, -100, 0.5, "8", True, None):
            with self.subTest(size=size), self.assertRaises(ValueError):
                queue.get_batch(size)
        self.assertEqual(queue.dispatched, 0)
        self.assertEqual(queue.epoch, 1)
        self.assertEqual(Counter(queue.get_batch(400)), Counter(self.games))


if __name__ == "__main__":
    unittest.main()
