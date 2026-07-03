# Dental Appointment Prediction System

PHP machine learning project using RubixML. Predicts dental appointment behavior from patient data — whether a patient will miss their next appointment, and how many days until their next visit.

Built as part of a machine learning course project using a PHP-native ML library instead of the usual Python stack.

---

## Models

| File | Algorithm | Type | Predicts |
|---|---|---|---|
| `dental_classifier.php` | Random Forest | Classification | Will patient miss appointment? (Yes/No) |
| `dental_mpl.php` | MLP Neural Network | Classification | Will patient miss appointment? (Yes/No) |
| `dental_regressor.php` | Gradient Boost | Regression | Days until next visit |
| `dental_mpl_regressor.php` | MLP Neural Network | Regression | Days until next visit |

## Dataset

Two CSV files in `data/` — 50 patient records each.

**Features used:**
- `days_since_last_visit`
- `visit_frequency`
- `missed_rate`
- `treatment_type`
- `complaint_type`
- `attendance_score`
- `treatment_repeat`
- `age`

**Targets:**
- `missed_appointment` (Yes/No) — classification
- `days_until_next_visit` (integer) — regression

## Stack

- PHP 8.x
- [RubixML](https://rubixml.com) — machine learning library for PHP
- Composer — dependency manager

## Setup

```bash
git clone https://github.com/mrmerozz/dental-ml.git
cd dental-ml
composer install
```

Then open `index.html` in your browser, or run any script directly:

```bash
php dental_classifier.php
php dental_mpl.php
php dental_regressor.php
php dental_mpl_regressor.php
```

## Project Structure

```
dental-ml/
├── data/
│   ├── dental_classifier.csv
│   └── dental_regressor.csv
├── dental_classifier.php
├── dental_mpl.php
├── dental_regressor.php
├── dental_mpl_regressor.php
├── index.html
├── composer.json
└── README.md
```

## Author

Romer Ecuben — [@mrmerozz](https://github.com/mrmerozz)

## License

MIT
