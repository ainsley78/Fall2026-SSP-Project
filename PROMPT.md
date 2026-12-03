# Prompts
## zero-shot

```text
Identify the key data element for each CIS recommendation. Use only these element names: ALLOWED ELEMENT NAMES. Return one JSON object with requirement IDs as keys and element names as values. Include every ID once. No extra text.
ID REQUIREMENT TITLE
```

If a requirement is missing from all three prompt responses, retry it individually:

```text
Choose the key data element for this CIS recommendation. Reply with one letter only.
ID REQUIREMENT TITLE
A: ELEMENT NAME
B: ELEMENT NAME
```

## few-shot

```text
Assign each recommendation to one allowed key data element. Example: 9.1 Set a file owner; 9.2 Restrict file permissions. Allowed names: file ownership, file permissions. Example output: {"9.1":"file ownership","9.2":"file permissions"}. Now use only these names: ALLOWED ELEMENT NAMES. Return only JSON with every input ID as a key.
ID REQUIREMENT TITLE
```

## chain-of-thought

```text
For each recommendation, identify the object being secured, consider the security setting, and choose the closest allowed key data element. Use only: ALLOWED ELEMENT NAMES. Work through the classification step by step, then return only the final JSON mapping each ID to one element name. Include every ID.
ID REQUIREMENT TITLE
```