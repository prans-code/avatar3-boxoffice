# Data Directory

This repository does **not** include full raw or processed datasets due to size, licensing, and scraping constraints.

Instead, it provides:
- data schemas and templates
- clear data provenance
- fully reproducible dataset-build pipelines

The goal is to allow others to **recreate the dataset locally** without redistributing proprietary or scraped data.

---

## 📁 Expected Directory Structure


Only templates and documentation are committed to version control.

---

## 🌐 Data Sources

### 1. TMDB API
Used to collect **pre-release metadata**, including:
- genres
- runtime
- original language
- collection / franchise identifiers

An API key is required and must be set as an environment variable:

```bash
TMDB_API_KEY=

