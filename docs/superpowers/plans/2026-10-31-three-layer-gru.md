Three-layer GRU comparison
1. Add layer count to training/export and NumPy inference, preserving old one-layer files.
2. Canonicalize case/whitespace before fold deduplication, shuffle with seed 42 before budget trimming/fold assignment, preserve exact original corpus copies; require symmetric standard-mode evaluation and assert no held-out line enters either training corpus.
3. Test exported three-layer inference against PyTorch and normalized fold separation.
4. Run all three folds, both languages, fixed delta=6, four epochs and existing corpus budget; save fold metrics and reproducibility metadata without replacing shipped weights.
5. Compare aggregate FP, FN and correction delay against fold-trained quadgrams.
