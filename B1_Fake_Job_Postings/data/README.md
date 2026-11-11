# Dataset: Real or Fake Job Postings (EMSCAD)

## Description
This dataset consists of 17,880 real-world job postings collected by the Employment Scam Aegean Dataset (EMSCAD) project, of which approximately 866 (~4.8%) are confirmed fraudulent. It includes both high-dimensional text attributes (title, company profile, description, requirements, benefits) and structured metadata (employment type, experience, education, function, telecommuting, company logo, screening questions).

- **Source**: Kaggle / University of the Aegean (EMSCAD)
- **URL**: [https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction)
- **Citation**: Vidros, S., Kolias, C., Kambourakis, G., & Akoglu, L. (2017). Automatic Detection of Online Recruitment Frauds: Characteristics, Methods, and a Public Dataset. Future Internet, 9(1), 6.

## Download Instructions

### Using Kaggle CLI
Ensure your Kaggle API token (`kaggle.json`) is placed in `~/.kaggle/`:
```bash
kaggle datasets download -d shivamb/real-or-fake-fake-jobposting-prediction --unzip -p data/
```
The file `fake_job_postings.csv` will be unzipped into this `data/` directory.

### Manual Download
1. Navigate to the [Kaggle Dataset Page](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction).
2. Click **Download (17 MB)**.
3. Unzip `fake_job_postings.csv` into `B1_Fake_Job_Postings/data/fake_job_postings.csv`.
