# models

This directory hosts industry models and model adaptation examples.

Each model lives in its own subdirectory named in snake_case (lowercase letters, digits, and underscores). The layout follows the `models/<model>/` structure of [cann-recipes-infer](https://gitcode.com/cann/cann-recipes-infer):

```text
models/
└── <model>/                 # Industry model adaptation example (snake_case)
    ├── README.md            # Model notes: source, dependencies, how to run, and validation results
    ├── requirements.txt     # Python dependencies
    └── ...                  # Model code / invocation scripts / configs
```

When adding a model:

- Name the subdirectory after the model (snake_case: lowercase letters, digits, and underscores only);
- The README must cover runtime dependencies and reproduction steps; if the model uses operators from this repo, note the corresponding operator project (e.g. `prediction/flash_attention`);
- Do not commit large files such as model weights; document how to obtain them in the README;
- This directory is not part of the root `build.sh` operator packaging.
