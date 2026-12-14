# AIDC validation-only methods

This directory documents calculations that do not define the paper's main results.  New
validation runs should use:

```bash
python -m employment.AIDC_employment.datacenter_employment.validation_cli \
  --case-dir <case> --output-dir <validation-output> \
  --indirect-method spend_io
```

`spend_io` retains the archived JEDI/IMPLAN-derived 14-industry purchaser-margin system and
JLARC/Minnesota/Georgia comparison rules. `legacy_ratio` retains historical total-to-direct
ratios. `--construction-method capex` is an optional sensitivity and requires an explicit
`--dollar-per-mw-construction`. None of these paths is selected by the production CLI, written
to the default production output, or used in the manuscript methodology.
