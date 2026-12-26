# Analysis note: checks to prepare

Open items to prepare for the analysis note. Add the date when an item is added; when one
is done, note the job ID and where the result is (plot, notebook).

## Open

- **EECs before background subtraction** (added 2026-12-21)
  - Today data.py and embed_cs.py save EECs only for CS jets: jets, subjets and pT,g
    come from CS, while pair weights use the raw track pTs (`_raw_jet`).
  - Nothing is saved for the unsubtracted jets except `presub_{pT,eta,phi}` in data.py.
  - Add EECs of the unsubtracted jets, binned in raw jet pT (e.g. `presub_eec_*`), to
    show the distributions before and after subtraction.

- **Background in jet events: data vs embedding** (added 2026-12-21)
  - Motivation: the embed (2067369) and data (2067402) EECs differ slightly at
    20-40 GeV.
  - embed_cs embeds only the constituents of the selected pp det jets, so its
    combined-event ρ is about the OO MB ρ. Real jet events also carry the hard
    scattering's underlying event and a centrality bias.
  - New histograms, same names in both scripts:
    - `cent_rho_jet_events`: ρ vs centrality.
    - `sigma_rho_jet_events`: σ vs ρ.
  - Fill condition:
    - embed_cs.py: events with a matched CS combined jet above 20 GeV.
    - data.py: events with a CS jet above 20 GeV.
  - Also add an all-events `sigma_rho` to embed_cs.py, to mirror data.py.
  - Keep the existing all-events `cent_rho` / `sigma_rho` for debugging.
  - To decide: ungroomed pT or pT,g for the 20 GeV condition; whether plot_rho.C
    draws the new histograms.
  - Other possible causes of the EEC difference to keep in mind: PYTHIA signal, the
    spectrum shape within the bin, unmatched/combinatorial CS jets in data.

## Done
