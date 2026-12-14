# Typical inference trace plots

This folder creates zero-gap stacked hourly bar charts for the weekday and weekend
inference traces in `inference_typical_trace.xlsx`.

## Inputs

- `inference_typical_trace.xlsx`: supplied workbook. The worksheet
  `inference_typical_trace` holds adjacent weekday and weekend data blocks with the
  `conversation`, `coding`, and `combined` values for hours 0–23.

## Scripts

- `inference_typical_trace_process.py`: reads the workbook, checks that the two
  components sum to `combined`, and writes one direct plotting-data CSV per day type
  to `data/`.
- `inference_typical_trace_plot.py`: reads only the CSV files in `data/` and creates
  the transparent figures. Each hour is rendered as a full-width bar (`width=1.0`),
  so adjacent bars have no gap.

Run from this folder:

```powershell
python inference_typical_trace_process.py
python inference_typical_trace_plot.py
```

## Outputs

- `inference_typical_trace.png` and `pdf/inference_typical_trace.pdf`: the 180 mm
  wide, two-panel weekday/weekend composite.
- `inference_typical_trace_weekday.png` and
  `pdf/inference_typical_trace_weekday.pdf`: weekday panel.
- `inference_typical_trace_weekend.png` and
  `pdf/inference_typical_trace_weekend.pdf`: weekend panel.

PNG outputs are 600 dpi with transparent figure and axes backgrounds. PDFs retain
editable vector text and bars.
