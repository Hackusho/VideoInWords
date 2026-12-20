import json
import tempfile
import unittest
from pathlib import Path

from prepare_manifest import main, make_manifest, read_rows


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.rows = [('a', 'first'), ('a', 'second'), ('b', 'third'),
                     ('c', 'fourth'), ('d', 'fifth'), ('a', 'first')]

    def test_group_separation_and_coverage(self):
        result = make_manifest(self.rows, validation_fraction=0.5)
        train = set(result['train_keys'])
        val = set(result['validation_keys'])
        self.assertFalse(train & val)
        self.assertEqual(train | val, {'a', 'b', 'c', 'd'})
        self.assertEqual(len(val), 2)
        self.assertEqual(result['annotation_rows'], 6)
        self.assertEqual(result['unique_annotations'], 5)

    def test_order_independent(self):
        self.assertEqual(make_manifest(self.rows), make_manifest(self.rows[::-1]))

    def test_small_split_keeps_both_sides(self):
        for fraction in (0.001, 0.999):
            result = make_manifest([('a', 'one'), ('b', 'two')], validation_fraction=fraction)
            self.assertEqual(len(result['train_keys']), 1)
            self.assertEqual(len(result['validation_keys']), 1)

    def test_invalid_fraction(self):
        for value in (0, 1, -1, float('nan'), float('inf')):
            with self.subTest(value=value), self.assertRaises(ValueError):
                make_manifest(self.rows, validation_fraction=value)

    def test_requires_two_images(self):
        with self.assertRaises(ValueError):
            make_manifest([('a', 'one'), ('a', 'two')])

    def test_jsonl_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'rows.jsonl'
            for bad in ('{', '[]', '{"image/key":"a","IIW":" "}',
                        '{"image/key":" a","IIW":"caption"}'):
                path.write_text(bad, encoding='utf-8')
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    read_rows(path)

    def test_cli_output_and_no_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / 'rows.jsonl'
            out = Path(folder) / 'manifest.json'
            source.write_text('\n'.join(json.dumps({'image/key': k, 'IIW': c})
                                        for k, c in self.rows), encoding='utf-8')
            self.assertEqual(main([str(source), str(out)]), 0)
            original = out.read_bytes()
            self.assertEqual(json.loads(original)['image_groups'], 4)
            with self.assertRaises(SystemExit) as cm:
                main([str(source), str(out)])
            self.assertEqual(cm.exception.code, 1)
            self.assertEqual(out.read_bytes(), original)


if __name__ == '__main__':
    unittest.main()
