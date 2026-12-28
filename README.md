# BURL - Between and within-group Uncertainty in Rates across Lineages.

BURL is a hierarchical Bayesian tool for phylogenetic comparative analysis of multivariate traits. It estimates a unique intraspecific distribution for each taxon, propagating uncertainty in 1) taxon means, 2) taxon variance-covariance matrices, and 3) missing data within a taxon into evolutionary parameter inference. BURL's output can be used in downstream comparative analyses on taxon means, taxon intraspecific covariance structure, or evolutionary rates and covariances, effectively propagating uncertainty in each parameter of interest into a downstream analysis, like phylogenetic ANOVA or modularity analyses.

BURL is described in Raskin et al. (2026) _A hierarchical Bayesian framework accommodates intraspecific and interspecific variation in multivariate traits_ available on [bioRxiv](https://doi.org/10.64898/2026.05.28.728593).

## Quick start

You need git, CMake (3.20 or newer) and a C++20 compiler (a recent GCC or Clang, or Apple Clang). Eigen is bundled.

```{bash}
git clone https://github.com/Levi-Raskin/BURL.git
cd BURL
cmake -S BURL -B BURL/build
cmake --build BURL/build -j
```

This builds the program `BURL/build/burl`. Then, still inside the `BURL` folder you cloned, analyze the example data (8 great ape taxa, 8 perikymata traits, with missing values):

```{bash}
./BURL/build/burl \
  -i examples/great_ape_perikymata.csv \
  -it examples/great_ape_tree.txt \
  -o examples/example \
  -n 100000 -p 10000 -s 100
```

This takes a few seconds and writes `examples/example_Outfile.tsv` (the posterior samples) and `examples/example_log.txt` (a record of the run). `./BURL/build/burl -h` prints the list of options.

To check your build, run `ctest --test-dir BURL/build --output-on-failure`. The tests run BURL on the example data and on a set of deliberately broken input files, and take about 10 seconds.

### Build options

By default BURL is built so that it runs on any computer of the same kind. To tune the build to the CPU of the computer you build on, add `-DBURL_NATIVE=ON` to the first `cmake` command. `BURL/build.sh` does a clean build; options after its name are passed on to `cmake`.

## Your data

BURL needs two files.

**1. The trait data, as a .csv (comma-separated) or .tsv (tab-separated) file.**

* The first row is a header with one name for each trait. The first column holds the taxon each row came from. Its header can be anything.
* Each other row is one specimen: the taxon name, then one number per trait. Several rows can share a taxon name; those are the specimens of that taxon.
* Taxon names must match the tip names in the tree exactly, including capitalization. `Homo_sapiens` and `Homo sapiens` are different names.
* Missing values: leave the cell empty or write `NA`, `N/A`, `NaN`, `?` or `.`. Anything else that is not a number (for example `12.3mm`) is an error, and the message names the line and column.
* Missing values are only supported for taxa with at least two specimens. For a taxon with one specimen, every trait must be filled in. Every trait must be observed in at least one specimen of every taxon, and every specimen must have at least one value.
* Use a point as the decimal mark. A file that is separated by semicolons is detected and reported.
* At least one taxon must have more than one specimen. If every taxon has a single specimen, BURL reduces to ordinary multivariate Brownian motion with no estimate of intraspecific variation.
* Trait names are carried into the output. Spaces and other special characters in them become `_` (`Decile 3` becomes `Decile_3`), and BURL tells you when it does this.

**2. The phylogeny, in Newick format with branch lengths** (a .txt, .nwk, .newick, .tre or .tree file holding one tree, for example `((A:1.0,B:1.0):2.0,C:3.0);`).

* Every branch needs a length. Branch lengths are taken as given and held fixed; uncertainty in the tree is not propagated.
* The tree must be binary (no polytomies); a root with three branches is fine. If you have polytomies, resolve them first (in R, `ape::multi2di(tree)`).
* NEXUS files are not supported. Export the tree as plain Newick (in R, `ape::write.tree`).
* Comments in square brackets (such as `[&R]`), internal node labels (such as support values) and Windows line endings are accepted and ignored.
* Tips that are in the tree but not in the data are dropped from the analysis, with a warning that lists them. Taxa that are in the data but not in the tree are an error, and the message lists them.

BURL does not rescale the data. Evolutionary variances and covariances are in the (squared) units of your traits per unit of branch length, so they depend on both. If your branch lengths are in millions of years and your traits are in tiny or huge units, the estimates can be hard to read; rescaling the traits or the branch lengths so that rates are not extreme is up to you. Use `-log T` only if you want the traits log-transformed before the analysis (all values must be positive).

## Running BURL

```{bash}
./BURL/build/burl -i data.csv -it tree.txt -o myrun -n 1000000
```

| Flag | Meaning | Default |
|---|---|---|
| `-i <file>` | Trait data file (.csv or .tsv). Required. | |
| `-it <file>` | Tree file (Newick). Required. | |
| `-o <name>` | Output name. Writes `<name>_Outfile.tsv` and `<name>_log.txt`. Give a name without an extension. Required. | |
| `-n <int>` | Chain length: number of MCMC cycles. | 1000000 |
| `-p <int>` | Print progress to the screen every `p` cycles. | n/100 |
| `-s <int>` | Save a posterior sample every `s` cycles. | n/1000 |
| `-nt <int>` | Threads for the update of the taxon covariance matrices. Only helps for large data sets (dozens of taxa and traits); BURL caps it at one less than the number of cores. | 1 |
| `-log T` | Log-transform the traits first. | F |
| `-sharedIntraspecific` | One intraspecific covariance matrix shared by all taxa instead of one per taxon (see below). | off |
| `-marginalLikelihood` | After the MCMC, estimate the log marginal likelihood with Chib's method and report it with a Monte Carlo standard error (see below). | off |
| `-citation` | Print version and citation information. | |
| `-h` | Print the help text. | |

Each progress line on the screen gives the cycle number and the log-likelihood before and after the update made at that cycle.

BURL runs one chain per run. To check that the chain has converged, run it two or more times with different `-o` names and compare the results. Each run starts from a different random seed, taken from the clock, so runs differ in the last digits even with the same settings. Nothing is discarded as burn-in in the output file.

If a file called `<name>_Outfile.tsv` or `<name>_log.txt` already exists, BURL warns you and overwrites it. 

### Which model, and comparing models

The default model gives every taxon its own intraspecific covariance matrix, and lets the data decide how much those matrices differ (they are all drawn from a common distribution whose spread is estimated). With `-sharedIntraspecific`, all taxa share one intraspecific covariance matrix (e.g., as in Felsenstein, 2008 or Hassler et al., 2022). To compare the two models, run both with `-marginalLikelihood` and compute the Bayes Factor comparing the two models. The reported standard error is approximate: it comes from batch means over the saved samples, and it does not include the uncertainty from choosing the point at which Chib's method is evaluated. It needs enough samples to work (a few hundred at least); with too few, BURL says it is not available. A longer run (`-n`) with more saved samples (a smaller `-s`) reduces standard error.

## Priors

* Evolutionary covariance matrix: inverse-Wishart with scale matrix omega_evo x I and p + 2 degrees of freedom (p is the number of traits), where omega_evo has a Gamma(shape 1, rate 1) prior. This is centred on a rate of 1 per unit of branch length and is heavy-tailed.
* Each taxon's covariance matrix (or the one shared matrix with `-sharedIntraspecific`): inverse-Wishart with scale matrix omega x Lambda0 and p + 2 degrees of freedom, where omega has a Gamma(shape a, rate a) prior (mean 1) that lets a taxon's matrix move away from the typical one.
* Lambda0, the typical intraspecific covariance matrix, has a Wishart prior with p + 2 degrees of freedom whose mean is the pooled within-taxon variance of the data times the identity matrix. The log file records that number.
* a, the amount of variation among taxa's matrices, has a uniform prior over 48 log-spaced values from 0.25 to 50.
* Taxon means follow multivariate Brownian motion along the tree, so the evolutionary model is their prior. Missing values are sampled along with everything else.

## Output

`<name>_Outfile.tsv` is a tab-separated table with one row per saved sample and these columns, using your taxon and trait names:

| Column | Contents |
|---|---|
| `n` | Cycle number |
| `lnL` | Log-likelihood |
| `evo_vcv_(trait1,trait2)` | Evolutionary covariance matrix, all entries |
| `evo_omega` | omega_evo |
| `intra_Lambda_(trait1,trait2)` | Lambda0, the typical intraspecific covariance matrix |
| `intra_omega_shape` | a |
| `<taxon>_mean_<trait>` | Mean of each taxon for each trait |
| `<taxon>_vcv_(trait1,trait2)` | Intraspecific covariance matrix of each taxon |
| `<taxon>_omega` | omega of each taxon |
| `missing_<taxon>_(k,trait)` | Imputed value of a missing cell: specimen k of that taxon (counting from 0, in file order) |

With `-sharedIntraspecific` the per-taxon `_vcv_` and `_omega` columns are replaced by `intra_vcv_(trait1,trait2)` and `intra_omega`.

`<name>_log.txt` records the version, the command line, the data (taxa, specimens, traits, missing values, tips left out), the priors, the run time and, if requested, the marginal likelihood with its standard error.

## Troubleshooting

* *"... taxa in the data file are not in the tree"*: the names differ. The message lists them and says when swapping spaces and underscores would fix it.
* *"... seems to be semicolon-separated"*: BURL reads comma-separated (.csv) or tab-separated (.tsv) files; export the file again with commas or tabs.
* *"... has more cells than the header"*: the line has an extra delimiter, or the file uses decimal commas (use a decimal point).
* *"not fully bifurcating"*: resolve polytomies, for example with `ape::multi2di`.
* *"Illegal instruction"* when you run a build made on another computer: rebuild without `-DBURL_NATIVE=ON`.

## Citation

Run `./BURL/build/burl -citation`, or cite the bioRxiv preprint above.
