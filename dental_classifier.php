<?php

require_once __DIR__ . '/vendor/autoload.php';

use Rubix\ML\Classifiers\RandomForest;
use Rubix\ML\Classifiers\ClassificationTree;
use Rubix\ML\PersistentModel;
use Rubix\ML\Persisters\Filesystem;
use Rubix\ML\Pipeline;
use Rubix\ML\Transformers\NumericStringConverter;
use Rubix\ML\Transformers\ZScaleStandardizer;
use Rubix\ML\Datasets\Labeled;
use Rubix\ML\CrossValidation\Metrics\Accuracy;
use Rubix\ML\Extractors\CSV;

echo "<h3>Random Forest — Classification</h3>";
echo "Predicts whether a patient will miss their appointment (Yes / No)<br><br>";

// load the dataset and split 80% train, 20% test
$dataset = Labeled::fromIterator(new CSV('data/dental_classifier.csv', true));
[$training, $testing] = $dataset->stratifiedSplit(0.8);

// build the model — 100 trees, max depth 10, 20% feature sampling
$estimator = new PersistentModel(
    new Pipeline(
        [
            new NumericStringConverter(),
            new ZScaleStandardizer(),
        ],
        new RandomForest(
            new ClassificationTree(10),
            100,
            0.2,
            true
        )
    ),
    new Filesystem('dental_rf_model.rbx', true)
);

$estimator->train($training);
echo "Training done.<br>";

// test on the held-out 20%
$predictions = $estimator->predict($testing);
$metric = new Accuracy();
$splitAccuracy = $metric->score($predictions, $testing->labels());
echo "Train/Test Accuracy: " . round($splitAccuracy, 4) . "<br><br>";

// manual 5-fold cross-validation
echo "5-Fold Cross-Validation:<br>";

$fullDataset = Labeled::fromIterator(new CSV('data/dental_classifier.csv', true));
$fullDataset = $fullDataset->randomize();

$k = 5;
$foldSize = (int) floor($fullDataset->numSamples() / $k);
$scores = [];

for ($i = 0; $i < $k; $i++) {
    $allSamples = $fullDataset->samples();
    $allLabels  = $fullDataset->labels();
    $testStart  = $i * $foldSize;

    $trainFold = new Labeled(
        array_merge(array_slice($allSamples, 0, $testStart), array_slice($allSamples, $testStart + $foldSize)),
        array_merge(array_slice($allLabels, 0, $testStart), array_slice($allLabels, $testStart + $foldSize))
    );
    $testFold = new Labeled(
        array_slice($allSamples, $testStart, $foldSize),
        array_slice($allLabels, $testStart, $foldSize)
    );

    $foldModel = new Pipeline(
        [new NumericStringConverter(), new ZScaleStandardizer()],
        new RandomForest(new ClassificationTree(10), 100, 0.2, true)
    );

    $foldModel->train($trainFold);
    $foldScore = $metric->score($foldModel->predict($testFold), $testFold->labels());
    $scores[] = $foldScore;
    echo "Fold " . ($i + 1) . ": " . round($foldScore, 4) . "<br>";
}

$avg = array_sum($scores) / count($scores);
echo "<br>Average CV Accuracy: " . round($avg, 4) . "<br>";
echo "<br><a href='index.html'>Back</a>";
