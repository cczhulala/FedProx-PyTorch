# -*- coding:utf-8 -*-
"""
Utilities
"""
import json
import os


def save_results(results, save_dir='results', filename='results.json'):
    os.makedirs(save_dir, exist_ok=True)
    filepath = os.path.join(save_dir, filename)

    existing = {}
    if os.path.exists(filepath):
        try:
            with open(filepath, 'r') as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                existing = loaded
        except (json.JSONDecodeError, IOError):
            pass

    if isinstance(results, dict):
        existing.update(results)

    with open(filepath, 'w') as f:
        json.dump(existing, f, indent=4)

    print(f'Results saved to {filepath}')
