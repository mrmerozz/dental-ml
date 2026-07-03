<?php

require_once __DIR__ . '/vendor/autoload.php';

use Rubix\ML\Classifiers\MultilayerPerceptron;
use Rubix\ML\NeuralNet\Layers\Dense;
use Rubix\ML\NeuralNet\Layers\Activation;
use Rubix\ML\NeuralNet\ActivationFunctions\ReLU;
use Rubix\ML\NeuralNet\Optimizers\Adam;
use Rubix\ML\NeuralNet\CostFunctions\CrossEntropy;
use Rubix\ML\PersistentModel;
use Rubix\ML\Persisters\Filesystem;
use Rubix\ML\Pipeline;
use Rubix\ML\Transformers\NumericStringConverter;
use Rubix\ML\Transformers\ZScaleStandardizer;
use Rubix\ML\Datasets\Labeled;
use Rubix\ML\Datasets\Unlabeled;
use Rubix\ML\CrossValidation\Metrics\Accuracy;
use Rubix\ML\Extractors\CSV;

echo "<h3>MLP Classifier — Neural Network</h3>";
echo "Predicts whether a patient will miss their appointment (Yes / No)<br><br>";

// load and split dataset
$dataset = Labeled::fromIterator(new CSV('data/dental_classifier.csv', true));
[$training, $testing] = $dataset->stratifiedSplit(0.8);

// 3-layer neural network: 128 → 64 → 32 with ReLU activation
// Adam optimizer, CrossEntropy loss, 100 epochs max
$estimator = new PersistentModel(
    new Pipeline(
        [
            new NumericStringConverter(),
            new ZScaleStandardizer(),
        ],
        new MultilayerPerceptron(
            [
                new Dense(128),
                new Activation(new ReLU()),
                new Dense(64),
                new Activation(new ReLU()),
                new Dense(32),
                new Activation(new ReLU()),
            ],
            128,
            new Adam(0.001),
            1e-4,
            100,
            1e-3,
            3,
            0.1,
            new CrossEntropy()
        )
    ),
    new Filesystem('dental_mlp_classifier_model.rbx', true)
);

$estimator->train($training);
echo "Training done.<br>";

$predictions = $estimator->predict($testing);
$metric = new Accuracy();
$splitAccuracy = $metric->score($predictions, $testing->labels());
echo "Train/Test Accuracy: " . round($splitAccuracy, 4) . "<br><br>";

// show prediction probabilities for first test sample
$sample = $testing->sample(0);
$unlabeled = Unlabeled::build([$sample]);
$probabilities = $estimator->proba($unlabeled);

echo "Probabilities for first test sample:<br>";
foreach ($probabilities[0] as $class => $prob) {
    echo "&nbsp;&nbsp;" . $class . ": " . round($prob, 4) . "<br>";
}

// 5-fold cross-validation
echo "<br>5-Fold Cross-Validation:<br>";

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
        new MultilayerPerceptron(
            [new Dense(128), new Activation(new ReLU()), new Dense(64), new Activation(new ReLU()), new Dense(32), new Activation(new ReLU())],
            128, new Adam(0.001), 1e-4, 100, 1e-3, 3, 0.1, new CrossEntropy()
        )
    );

    $foldModel->train($trainFold);
    $foldScore = $metric->score($foldModel->predict($testFold), $testFold->labels());
    $scores[] = $foldScore;
    echo "Fold " . ($i + 1) . ": " . round($foldScore, 4) . "<br>";
}

$avg = array_sum($scores) / count($scores);
echo "<br>Average CV Accuracy: " . round($avg, 4) . "<br>";
echo "<br><a href='index.html'>Back</a>";
