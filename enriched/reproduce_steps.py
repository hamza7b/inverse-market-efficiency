"""Steps for the enriched features, GRU, and baseline reproduction part (Sections II-A, VI-A, VI-C)."""

STEPS = [
    dict(
        name="preprocess",
        report="II-A, VI-A (clean Ikica snapshots & 70-col blocks)",
        script="enriched/preprocess_ikica.py",
        args=[],
        needs=["inverse_experimental_markets-main/data/Data.csv"],
        makes=["enriched/results/preprocess_check.json"],
        slow=False,
    ),
    dict(
        name="paper_gbt_collapse",
        report="II-A (Fig. 1: 3-tree GBT vs constant spread rule)",
        script="enriched/plot_paper_gbt_collapse.py",
        args=[],
        needs=["enriched/cache/ikica_snapshots.ft"],
        makes=[
            "enriched/results/fig_paper_gbt_collapse.png",
            "enriched/results/paper_gbt_collapse.json",
        ],
        slow=False,
    ),
    dict(
        name="baselines",
        report="VI-A (scikit-learn reproduction of 4 paper baselines)",
        script="enriched/run_baselines.py",
        args=[],
        needs=["enriched/cache/ikica_snapshots.ft"],
        makes=[
            "enriched/results/baselines_cep.csv",
            "enriched/results/baselines_ae.csv",
        ],
        slow=False,
    ),
    dict(
        name="models_and_ablation",
        report="VI-A, VI-C, VIII (70-col GBT/GRU, Wilcoxon tests, LOBO)",
        script="enriched/run_enriched_models.py",
        args=[],
        needs=[
            "enriched/cache/ikica_snapshots.ft",
            "enriched/cache/ikica_teammate_blocks.npz",
        ],
        needs_modules=["torch"],
        makes=[
            "enriched/results/cv_selected_params.json",
            "enriched/results/models_cep.csv",
            "enriched/results/models_ae.csv",
            "enriched/results/significance_cep.csv",
            "enriched/results/significance_ae.csv",
            "enriched/results/block_importance.csv",
            "enriched/results/lobo_ablation.csv",
            "enriched/results/fig0_cv_sensitivity.png",
            "enriched/results/fig1_bucketed_ape.png",
            "enriched/results/fig2_feature_importance.png",
            "enriched/results/fig3_trajectory.png",
            "enriched/results/fig4_block_ablation.png",
        ],
        slow=True,
    ),
]
