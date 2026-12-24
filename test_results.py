import csv
import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import check_results


class EvidenceTests(unittest.TestCase):
    def test_complete_matrix(self):
        output = io.StringIO()
        with redirect_stdout(output):
            check_results.main()
        for expected in ('+71.52%', '+12.83%', '+4.57%', '25,344 requests', '1,514,304 output tokens'):
            self.assertIn(expected, output.getvalue())

    def test_missing_offline_batch(self):
        with patch.object(Path, 'open', return_value=io.StringIO('method,batch_size\n')):
            with self.assertRaisesRegex(ValueError, '22 offline batches'):
                check_results.check_offline()

    def test_finish_mismatch(self):
        with (check_results.ROOT / 'matches.csv').open() as stream:
            row = next(csv.DictReader(stream))
        row['finish_matches'] = '0'
        samples = {check_results.key(row): {row['run']: {'output': int(row['output'])}}}
        content = ','.join(row) + '\n' + ','.join(row.values()) + '\n'
        with patch.object(Path, 'open', return_value=io.StringIO(content)):
            with self.assertRaisesRegex(ValueError, 'Reported mismatch'):
                check_results.check_matches(samples)
