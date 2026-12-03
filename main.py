import argparse
import csv
import io
import json
import os
import re
import sqlite3
import subprocess
import tempfile
import zipfile
from collections import Counter
from contextlib import closing
from pathlib import Path
import fitz
import pandas as pd
import yaml

MODEL = 'google/gemma-3-1b-it'
NAMES = 'NO DIFFERENCES IN REGARDS TO ELEMENT NAMES'
REQUIREMENTS = 'NO DIFFERENCES IN REGARDS TO ELEMENT REQUIREMENTS'
COLUMNS = ['FilePath', 'DefaultSeverity', 'RULEID', 'COUNT']
GROUPS = {
    '1': ['/etc/containerd/config.toml', '/etc/default/docker', '/etc/docker', '/etc/docker/daemon.json', '/etc/sysconfig/docker', '/run/containerd', '/usr/bin/containerd', '/usr/bin/containerd-shim', '/usr/bin/containerd-shim-runc-v1', '/usr/bin/containerd-shim-runc-v2', '/usr/bin/runc', '/var/lib/docker', 'Docker daemon', 'Docker version', 'container host', 'container storage partition', 'containerd.sock', 'docker.service', 'docker.sock', 'docker.socket'],
    '2': ['AUFS storage driver', 'Docker client authorization', 'Docker daemon', 'additional privileges', 'base device size', 'cgroups', 'daemon logging level', 'daemon seccomp profile', 'default bridge network', 'devicemapper storage driver', 'experimental features', 'image registries', 'iptables', 'live restore', 'remote logging', 'ulimit', 'user namespaces', 'userland proxy'],
    '3': ['/etc/default/docker', '/etc/docker', '/etc/docker/daemon.json', '/etc/sysconfig/docker', 'Docker server certificate', 'Docker server private key', 'TLS CA certificate', 'containerd.sock', 'docker.service', 'docker.sock', 'docker.socket', 'registry certificates'],
    '4': ['COPY instruction', 'Docker content trust', 'Dockerfile secrets', 'HEALTHCHECK instruction', 'base images', 'container user', 'image vulnerability scanning', 'installed packages', 'package update instructions', 'setuid and setgid permissions', 'signed artifacts'],
    '5': ['AppArmor profile', 'CPU priority', 'IPC namespace', 'Linux capabilities', 'PID limit', 'SELinux options', 'UTS namespace', 'additional privileges', 'cgroups', 'container health', 'container ports', 'container seccomp profile', 'default bridge network', 'docker exec privileges', 'docker exec user', 'docker.sock', 'host devices', 'host interface binding', 'image versions', 'memory limit', 'mount propagation', 'network namespace', 'privileged containers', 'process namespace', 'restart policy', 'root filesystem', 'sensitive host mounts', 'sshd', 'swarm mode', 'ulimit', 'user namespaces'],
    '6': ['container sprawl', 'image sprawl'],
    '7': ['management plane traffic', 'swarm CA certificates', 'swarm auto-lock key', 'swarm manager auto-lock', 'swarm manager nodes', 'swarm node certificates', 'swarm overlay networks', 'swarm secrets', 'swarm service interface']
}

def read_documents(first, second):
    documents = []
    for filename in (first, second):
        path = Path(filename)
        if path.suffix.lower() != '.pdf' or not path.is_file():
            raise ValueError('A PDF file is required: ' + str(path))
        rows = {}
        with fitz.open(path) as pdf:
            if pdf.needs_pass or not pdf.is_pdf:
                raise ValueError('Cannot read PDF: ' + str(path))
            for page in pdf:
                match = re.search(r'^\s*(\d+\.\d+(?:\.\d+)?)\s+(.+?)\s*\((Manual|Automated)\)\s*\n\s*Profile Applicability:', page.get_text(), re.M | re.S)
                if match and len(match.group(2)) < 400:
                    rows[match.group(1)] = ' '.join(match.group(2).split())
        if not rows:
            raise ValueError('No CIS requirements found: ' + str(path))
        documents.append(rows)
    return documents

def zero_shot(rows, labels):
    return ('Identify the key data element for each CIS recommendation. Use only these element names: '
            + ', '.join(labels) + '. Return one JSON object with requirement IDs as keys and element names as values. '
            'Include every ID once. No extra text.\n' + '\n'.join(k + ' ' + v for k, v in rows.items()))

def few_shot(rows, labels):
    return ('Assign each recommendation to one allowed key data element. Example: 9.1 Set a file owner; '
            '9.2 Restrict file permissions. Allowed names: file ownership, file permissions. '
            'Example output: {"9.1":"file ownership","9.2":"file permissions"}. '
            'Now use only these names: ' + ', '.join(labels) + '. Return only JSON with every input ID as a key.\n'
            + '\n'.join(k + ' ' + v for k, v in rows.items()))

def chain_of_thought(rows, labels):
    return ('For each recommendation, identify the object being secured, consider the security setting, '
            'and choose the closest allowed key data element. Use only: ' + ', '.join(labels)
            + '. Work through the classification step by step, then return only the final JSON mapping each ID '
            'to one element name. Include every ID.\n' + '\n'.join(k + ' ' + v for k, v in rows.items()))

def extract_kdes(rows, generate, records, source):
    elements = {}
    completed = 0
    for section, labels in GROUPS.items():
        canonical = {label.casefold(): label for label in labels}
        section_rows = {k: v for k, v in rows.items() if k.split('.')[0] == section}
        items = list(section_rows.items())
        for start in range(0, len(items), 12):
            batch = dict(items[start:start + 12])
            votes = {key: [] for key in batch}
            for kind, make_prompt in [('zero-shot', zero_shot), ('few-shot', few_shot), ('chain-of-thought', chain_of_thought)]:
                prompt = make_prompt(batch, labels)
                answer = generate(prompt)
                records.append((source, kind, prompt, answer))
                for key, value in re.findall(r'"(\d+\.\d+(?:\.\d+)?)"\s*:\s*"([^"\n]+)"', answer):
                    value = value.strip().casefold()
                    if key in votes and value in canonical:
                        votes[key].append(canonical[value])
            for key, choices in votes.items():
                if not choices:
                    options = {chr(65 + i): label for i, label in enumerate(labels)}
                    prompt = ('Choose the key data element for this CIS recommendation. Reply with one letter only.\n'
                              + key + ' ' + batch[key] + '\n' + '\n'.join(letter + ': ' + label for letter, label in options.items()))
                    answer = generate(prompt, list(options))
                    records.append((source, 'zero-shot retry', prompt, answer))
                    choice = answer.strip().upper()
                    if choice not in options:
                        raise ValueError('Gemma returned an invalid choice for ' + key + ' in ' + source)
                    choices = [options[choice]]
                name = Counter(choices).most_common(1)[0][0]
                elements.setdefault(name, []).append(batch[key])
            completed += len(batch)
            print(source + ": " + str(completed) + " of " + str(len(rows)) + " requirements classified", flush=True)
    if sum(len(v) for v in elements.values()) != len(rows):
        raise ValueError('Some requirements were not classified.')
    return {'element' + str(i): {'name': name, 'requirements': sorted(set(reqs))} for i, (name, reqs) in enumerate(sorted(elements.items()), 1)}

def save_llm_output(records, filename):
    with open(filename, 'w', encoding='utf-8') as file:
        for source, kind, prompt, answer in records:
            file.write('*LLM Name*\n' + MODEL + '\n*Prompt Used*\n' + prompt + '\n*Prompt Type*\n' + kind + '\n*LLM Output*\n' + answer + '\nDocument: ' + source + '\n\n')

def read_yaml(first, second):
    documents = []
    for filename in (first, second):
        with open(filename, encoding='utf-8') as file:
            data = yaml.safe_load(file)
        if not isinstance(data, dict) or not data:
            raise ValueError('Invalid KDE file: ' + str(filename))
        result = {}
        for item in data.values():
            if not isinstance(item, dict) or not isinstance(item.get('name'), str) or not isinstance(item.get('requirements'), list):
                raise ValueError('Invalid KDE entry: ' + str(filename))
            if not all(isinstance(req, str) for req in item['requirements']):
                raise ValueError('Requirements must be strings.')
            result.setdefault(item['name'], set()).update(item['requirements'])
        documents.append(result)
    return documents

def compare_names(first, second, filename):
    differences = sorted(set(first) ^ set(second))
    Path(filename).write_text('\n'.join(differences or [NAMES]) + '\n', encoding='utf-8')
    return differences

def compare_requirements(first, second, filename):
    left = {(name, req) for name, reqs in first.items() for req in reqs}
    right = {(name, req) for name, reqs in second.items() for req in reqs}
    differences = sorted(left ^ right)
    with open(filename, 'w', encoding='utf-8', newline='') as file:
        if differences:
            csv.writer(file).writerows(differences)
        else:
            file.write(REQUIREMENTS + '\n')
    return differences

def read_differences(first, second):
    return [Path(path).read_text(encoding='utf-8').strip() for path in (first, second)]

def map_rules(differences, filename):
    names, requirements = differences
    if names == NAMES and requirements == REQUIREMENTS:
        result = ['NO DIFFERENCES FOUND']
    else:
        rules = set()
        mapping = {
            'a user for the container has been created': ['DL3002'],
            'unnecessary packages are not installed in the container': ['DL3015'],
            'copy is used instead of add in dockerfiles': ['DL3020']
        }
        if requirements != REQUIREMENTS:
            for row in csv.reader(io.StringIO(requirements)):
                if len(row) == 2:
                    for text, codes in mapping.items():
                        if text in row[1].lower():
                            rules.update(codes)
        result = sorted(rules) or ['NO MAPPING FOUND']
    Path(filename).write_text('\n'.join(result) + '\n', encoding='utf-8')
    return result

def run_hadolint(dataset, rule_file, executable='hadolint', checkpoint=None, failures=None):
    rules = Path(rule_file).read_text(encoding='utf-8').split()
    selected = set(rules) if rules and all(re.fullmatch(r'(DL|SC)\d+', rule) for rule in rules) else None
    if selected is None and ' '.join(rules) not in ('NO DIFFERENCES FOUND', 'NO MAPPING FOUND'):
        raise ValueError('Invalid Hadolint rule file.')
    counts = Counter()
    failures = [] if failures is None else failures
    scanned = 0
    env = {key: value for key, value in os.environ.items() if not key.startswith('HADOLINT_')}
    stat = Path(dataset).stat()
    identity = json.dumps([str(Path(dataset).resolve()), stat.st_size, stat.st_mtime_ns, rules, executable])
    with closing(sqlite3.connect(str(checkpoint) if checkpoint else ':memory:')) as db, zipfile.ZipFile(dataset) as archive, tempfile.TemporaryDirectory() as directory:
        db.execute('CREATE TABLE IF NOT EXISTS metadata (identity TEXT)')
        db.execute('CREATE TABLE IF NOT EXISTS batches (start INTEGER PRIMARY KEY, findings TEXT, errors TEXT)')
        previous = db.execute('SELECT identity FROM metadata').fetchone()
        if previous and previous[0] != identity:
            raise ValueError('Scan checkpoint belongs to different inputs. Rename the checkpoint before starting a new scan.')
        if not previous:
            db.execute('INSERT INTO metadata VALUES (?)', (identity,))
            db.commit()
        folder = Path(directory)
        config = folder / 'hadolint.yaml'
        ignored = []
        if selected is not None:
            codes = {'DL' + str(i) for i in range(1000, 5000)} | {'SC' + str(i) for i in range(1000, 3000)}
            ignored = sorted(codes - selected)
        config.write_text(yaml.safe_dump({'ignored': ignored}), encoding='utf-8')
        files = [item for item in archive.infolist() if not item.is_dir() and not item.filename.startswith('__MACOSX/') and 'dockerfile' in Path(item.filename).name.lower()]
        if not files:
            raise ValueError('No Dockerfiles found in dataset.')

        def scan(paths, batch_counts, batch_errors):
            command = [executable, '--config', str(config), '--format', 'json', '--no-fail', '--disable-ignore-pragma'] + list(paths)
            try:
                result = subprocess.run(command, text=True, encoding='utf-8', capture_output=True, check=True, env=env)
                findings = json.loads(result.stdout)
            except (subprocess.CalledProcessError, UnicodeError, json.JSONDecodeError) as error:
                if len(paths) > 1:
                    items = list(paths.items())
                    middle = len(items) // 2
                    scan(dict(items[:middle]), batch_counts, batch_errors)
                    scan(dict(items[middle:]), batch_counts, batch_errors)
                else:
                    detail = str(getattr(error, 'stderr', '') or error).strip()
                    message = next(iter(paths.values())) + ': ' + detail
                    batch_errors.append(message)
                    print('Hadolint failed on', message, flush=True)
                return
            for finding in findings:
                if selected is None or finding['code'] in selected:
                    batch_counts[(paths[finding['file']], finding['level'], finding['code'])] += 1

        saved = db.execute('SELECT COUNT(*) FROM batches').fetchone()[0]
        if saved:
            print('Resuming with', saved, 'saved batches', flush=True)
        for start in range(0, len(files), 64):
            cached = db.execute('SELECT findings, errors FROM batches WHERE start = ?', (start,)).fetchone()
            if cached and not json.loads(cached[1]):
                rows, batch_errors = map(json.loads, cached)
            else:
                paths = {}
                for i, item in enumerate(files[start:start + 64]):
                    path = folder / (str(i) + '.Dockerfile')
                    path.write_bytes(archive.read(item))
                    paths[str(path)] = item.filename
                batch_counts = Counter()
                batch_errors = []
                scan(paths, batch_counts, batch_errors)
                if len(batch_errors) == len(paths):
                    raise RuntimeError('Hadolint failed on every file in a batch. Previous batches are saved. Last error: ' + batch_errors[-1])
                rows = [list(key) + [count] for key, count in batch_counts.items()]
                db.execute('INSERT OR REPLACE INTO batches VALUES (?, ?, ?)', (start, json.dumps(rows), json.dumps(batch_errors)))
                db.commit()
            for row in rows:
                counts[tuple(row[:3])] += row[3]
            failures.extend(batch_errors)
            scanned += min(64, len(files) - start)
            if scanned % 1024 == 0 or scanned == len(files):
                print('Processed', scanned, 'of', len(files), '(' + str(len(failures)) + ' failed)', flush=True)
    if failures and checkpoint is None:
        raise RuntimeError('Hadolint failed on ' + str(len(failures)) + ' files: ' + failures[0])
    return pd.DataFrame([list(key) + [count] for key, count in counts.items()], columns=COLUMNS)

def save_csv(frame, filename):
    frame.to_csv(filename, columns=COLUMNS, index=False)

def load_model():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16 if device == 'cuda' else torch.float32).to(device).eval()

    def generate(prompt, choices=None):
        messages = [{'role': 'user', 'content': prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, add_special_tokens=False, return_tensors='pt').to(device)
        with torch.inference_mode():
            if choices is not None:
                tokens = [tokenizer.encode(choice, add_special_tokens=False) for choice in choices]
                if any(len(token) != 1 for token in tokens):
                    raise ValueError('Choice labels must be single tokens.')
                allowed = [token[0] for token in tokens]
                output = model.generate(**inputs, max_new_tokens=1, do_sample=False, prefix_allowed_tokens_fn=lambda batch_id, input_ids: allowed)
                return choices[allowed.index(output[0, -1].item())]
            output = model.generate(**inputs, max_new_tokens=600, do_sample=False)
        return tokenizer.decode(output[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)

    return generate

def scan_results(dataset, rule_file, executable, folder):
    failures = []
    frame = run_hadolint(dataset, rule_file, executable, folder.parent / (folder.name + '-scan-checkpoint.sqlite3'), failures)
    if failures:
        save_csv(frame, folder / 'results-partial.csv')
        (folder / 'scan-errors.txt').write_text('\n'.join(failures) + '\n', encoding='utf-8')
        raise SystemExit('Scan completed with ' + str(len(failures)) + ' failed files. See scan-errors.txt and results-partial.csv.')
    save_csv(frame, folder / 'results.csv')
    for name in ('results-partial.csv', 'scan-errors.txt'):
        (folder / name).unlink(missing_ok=True)

def main():
    cli = argparse.ArgumentParser()
    cli.add_argument('first')
    cli.add_argument('second')
    cli.add_argument('dataset', nargs='?', default='dockerfiles.zip')
    cli.add_argument('--output', default='outputs')
    cli.add_argument('--hadolint', default='hadolint')
    cli.add_argument('--extract-only', action='store_true')
    cli.add_argument('--scan-only', action='store_true')
    args = cli.parse_args()
    if args.scan_only and args.extract_only:
        cli.error('Choose only one of --scan-only and --extract-only.')
    if args.scan_only:
        folder = Path(args.output)
        scan_results(args.dataset, folder / 'rules.txt', args.hadolint, folder)
        print('Finished:', folder)
        return
    first, second = read_documents(args.first, args.second)
    if not args.extract_only and not zipfile.is_zipfile(args.dataset):
        cli.error('Provide the course Dockerfile dataset ZIP or use --extract-only.')
    folder = Path(args.output)
    folder.mkdir(parents=True, exist_ok=True)
    names = [Path(args.first).stem, Path(args.second).stem]
    if names[0] == names[1]:
        names = [names[0] + '-first', names[1] + '-second']
    paths = [folder / (name + '-kdes.yaml') for name in names]
    records = []
    generate = load_model()
    try:
        for i, rows in enumerate((first, second)):
            print('Extracting', names[i], flush=True)
            if i == 1 and rows == first:
                data = yaml.safe_load(paths[0].read_text(encoding='utf-8'))
            else:
                data = extract_kdes(rows, generate, records, names[i])
            paths[i].write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding='utf-8')
    finally:
        save_llm_output(records, folder / 'llm-output.txt')
    left, right = read_yaml(*paths)
    name_file = folder / 'name-differences.txt'
    req_file = folder / 'requirement-differences.txt'
    compare_names(left, right, name_file)
    compare_requirements(left, right, req_file)
    rule_file = folder / 'rules.txt'
    map_rules(read_differences(name_file, req_file), rule_file)
    if not args.extract_only:
        scan_results(args.dataset, rule_file, args.hadolint, folder)
    print('Finished:', folder)

if __name__ == '__main__':
    main()
