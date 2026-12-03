import json
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
import fitz
import pandas as pd
import yaml
import main

class ProjectTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.folder = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        self.rows = {'4.1': 'Ensure that a user for the container has been created'}

    def test_read_documents(self):
        path = self.folder / 'sample.pdf'
        with fitz.open() as pdf:
            pdf.new_page().insert_text((40, 40), '4.1 Ensure that a user for the container has been created (Manual)\nProfile Applicability:')
            pdf.save(path)
        self.assertEqual(main.read_documents(path, path), [self.rows, self.rows])
        with self.assertRaises(ValueError):
            main.read_documents(path, self.folder / 'missing.pdf')

    def test_zero_shot(self):
        self.assertIn('4.1', main.zero_shot(self.rows, ['container user']))

    def test_few_shot(self):
        self.assertIn('Example output', main.few_shot(self.rows, ['container user']))

    def test_chain_of_thought(self):
        self.assertIn('step by step', main.chain_of_thought(self.rows, ['container user']))

    def test_extract_kdes(self):
        records = []
        result = main.extract_kdes(self.rows, lambda prompt: '{"4.1":"container user"}', records, 'sample')
        self.assertEqual(result['element1']['requirements'], list(self.rows.values()))
        self.assertEqual(len(records), 3)

    def test_extract_kdes_retry(self):
        records = []
        rows = {'1.2.1': 'Ensure the container host has been Hardened'}
        def generate(prompt, choices=None):
            if choices is None:
                return '{}'
            return choices[main.GROUPS['1'].index('container host')]
        result = main.extract_kdes(rows, generate, records, 'sample')
        self.assertEqual(result['element1']['name'], 'container host')
        self.assertEqual(result['element1']['requirements'], list(rows.values()))
        self.assertEqual(len(records), 4)
        self.assertEqual(records[-1][1], 'zero-shot retry')

    def test_save_llm_output(self):
        path = self.folder / 'llm.txt'
        main.save_llm_output([('sample', 'zero-shot', 'prompt', 'answer')], path)
        text = path.read_text()
        self.assertIn(main.MODEL, text)
        self.assertIn('*LLM Output*\nanswer', text)

    def test_read_yaml(self):
        path = self.folder / 'sample.yaml'
        path.write_text(yaml.safe_dump({'element1': {'name': 'user', 'requirements': ['req']}}))
        self.assertEqual(main.read_yaml(path, path), [{'user': {'req'}}, {'user': {'req'}}])

    def test_compare_names(self):
        path = self.folder / 'names.txt'
        self.assertEqual(main.compare_names({'user': {'a'}}, {'image': {'b'}}, path), ['image', 'user'])
        main.compare_names({}, {}, path)
        self.assertEqual(path.read_text().strip(), main.NAMES)

    def test_compare_requirements(self):
        path = self.folder / 'req.txt'
        self.assertEqual(main.compare_requirements({'user': {'a'}}, {'user': {'b'}}, path), [('user', 'a'), ('user', 'b')])
        main.compare_requirements({}, {}, path)
        self.assertEqual(path.read_text().strip(), main.REQUIREMENTS)

    def test_read_differences(self):
        first = self.folder / 'first.txt'
        second = self.folder / 'second.txt'
        first.write_text('user\n')
        second.write_text('user,req\n')
        self.assertEqual(main.read_differences(first, second), ['user', 'user,req'])

    def test_map_rules(self):
        path = self.folder / 'rules.txt'
        self.assertEqual(main.map_rules(['container user', 'container user,' + self.rows['4.1']], path), ['DL3002'])
        self.assertEqual(main.map_rules([main.NAMES, main.REQUIREMENTS], path), ['NO DIFFERENCES FOUND'])
        self.assertEqual(main.map_rules(['host access', 'host access,other'], path), ['NO MAPPING FOUND'])

    def test_run_hadolint(self):
        dataset = self.folder / 'dockerfiles.zip'
        rules = self.folder / 'rules.txt'
        with zipfile.ZipFile(dataset, 'w') as archive:
            archive.writestr('sample/Dockerfile', 'FROM ubuntu\nUSER root\n')
        rules.write_text('DL3002')
        findings = [{'code': 'DL3002', 'level': 'warning'}, {'code': 'DL3002', 'level': 'warning'}, {'code': 'DL3006', 'level': 'warning'}]
        with patch('main.subprocess.run') as run:
            def scan(command, **kwargs):
                config = yaml.safe_load(Path(command[2]).read_text())
                self.assertIn('DL3006', config['ignored'])
                self.assertNotIn('DL3002', config['ignored'])
                run.return_value.stdout = json.dumps([dict(finding, file=command[-1]) for finding in findings])
                return run.return_value
            run.side_effect = scan
            result = main.run_hadolint(dataset, rules)
        self.assertEqual(result.values.tolist(), [['sample/Dockerfile', 'warning', 'DL3002', 2]])
        self.assertEqual(run.call_args.args[0][0], 'hadolint')

    def test_scan_checkpoint(self):
        dataset = self.folder / 'dockerfiles.zip'
        rules = self.folder / 'rules.txt'
        checkpoint = self.folder / 'scan.sqlite3'
        with zipfile.ZipFile(dataset, 'w') as archive:
            archive.writestr('good/Dockerfile', 'FROM ubuntu')
            archive.writestr('bad/Dockerfile', 'bad')
        rules.write_text('NO MAPPING FOUND')
        failures = []
        with patch('main.subprocess.run') as run:
            def scan(command, **kwargs):
                paths = command[7:]
                if any(Path(path).read_text() == 'bad' for path in paths):
                    raise subprocess.CalledProcessError(1, command, stderr='invalid input')
                run.return_value.stdout = json.dumps([{'file': path, 'code': 'DL3006', 'level': 'warning'} for path in paths])
                return run.return_value
            run.side_effect = scan
            frame = main.run_hadolint(dataset, rules, checkpoint=checkpoint, failures=failures)
        self.assertEqual(frame.values.tolist(), [['good/Dockerfile', 'warning', 'DL3006', 1]])
        self.assertEqual(failures, ['bad/Dockerfile: invalid input'])
        with patch('main.subprocess.run') as run:
            run.return_value.stdout = '[]'
            main.run_hadolint(dataset, rules, checkpoint=checkpoint)
            run.assert_called_once()
        with patch('main.subprocess.run') as run:
            main.run_hadolint(dataset, rules, checkpoint=checkpoint)
            run.assert_not_called()

    def test_save_csv(self):
        path = self.folder / 'results.csv'
        frame = pd.DataFrame([['Dockerfile', 'warning', 'DL3002', 2]], columns=main.COLUMNS)
        main.save_csv(frame, path)
        self.assertEqual(pd.read_csv(path).values.tolist(), frame.values.tolist())

if __name__ == '__main__':
    unittest.main()