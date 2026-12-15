import unittest

from clauses import ClauseStream


class Clauses(unittest.TestCase):
    def test_no_partial_numbers_titles_or_initials(self):
        stream = ClauseStream()
        for n, token in enumerate(
            ["Dr.", " J. Kim walked 3.", "14 miles in the U.S. "]
        ):
            stream.push(n, token)
            self.assertFalse(stream.slots[0].done())
        stream.push(3, "It was sunny. ")
        self.assertEqual(
            stream.slots[0].result(0),
            "Dr. J. Kim walked 3.14 miles in the U.S. It was sunny.",
        )
        stream.push(4, "Final words", final=True)
        self.assertEqual(stream.slots[1].result(0), "Final words")
        self.assertIsNone(stream.slots[2].result(0))
        with self.assertRaises(ValueError):
            stream.push(5, "Late.")

    def test_order_and_budget(self):
        stream = ClauseStream()
        with self.assertRaises(ValueError):
            stream.push(1, "Dropped")
        stream.push(0, "One. Two? Three! Four. Five.", final=True)
        self.assertEqual(
            [f.result(0) for f in stream.slots],
            ["One.", "Two?", "Three!", "Four. Five."],
        )
        with self.assertRaises(ValueError):
            stream.push(0, "Duplicate")
        for value in ("", "x" * 161, "One. Two. Three. " + "last " * 38):
            stream = ClauseStream()
            with self.assertRaises(ValueError):
                stream.push(0, value, final=True)
            self.assertTrue(stream.cancelled)
