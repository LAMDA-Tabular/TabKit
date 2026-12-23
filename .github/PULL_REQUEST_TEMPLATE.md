## Summary

<!-- What problem does this solve? Describe the change and any user-visible impact. -->

<!-- Link a related issue if one exists. You can submit a PR without opening an issue first. -->

## How to verify

<!-- Give a minimal example or commands, expected behavior, actual results and any skipped checks with reasons. For a bug fix, include a test that reproduces the bug on main. -->
<!-- For performance changes, report quality and timings before and after under matching conditions. -->

## Checklist

- [ ] I updated tests, documentation and examples where applicable.
- [ ] I checked attribution, licenses and any separate checkpoint terms.
- [ ] I checked the diff and shared logs for private data, credentials, local paths, weights and fitted snapshots.

## New catalog models and variants

<!-- Delete this section for other changes. Repeat for each added variant. You can use a draft PR for early feedback. -->

Before merge, provide the released weights and TabKit's TabArena-Lite results for each variant.

- Model name, size and supported tasks —
- Released weights (URL or Hub ID, exact revision and filename) —
- Weight license and access instructions —
- Command to load these weights and expected predictions —
- [Model card](https://github.com/LAMDA-Tabular/TabKit/blob/main/docs/model-cards/TEMPLATE.md) and catalog entry —
- Training recipe for an original model or upstream revision for an adaptation —
- [TabArena-Lite results](https://github.com/LAMDA-Tabular/TabKit/blob/main/.github/PULL_REQUEST_TEMPLATE/tabarena-lite.md) (required) —
- [BeyondArena Lite results](https://github.com/LAMDA-Tabular/TabKit/blob/main/.github/PULL_REQUEST_TEMPLATE/beyondarena-lite.md) (optional) —

<!-- Omit the optional line if unused. For each report, paste or link the table, commands, split-level results, failures and exclusions. Mark the upstream row N/A if there is no adapter. -->

- [ ] I verified each supported task with the linked weights and used those revisions for the reported results.
