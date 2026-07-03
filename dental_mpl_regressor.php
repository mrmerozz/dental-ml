<?php

require_once __DIR__ . '/vendor/autoload.php';

use Rubix\ML\Regressors\MLPRegressor;
use Rubix\ML\NeuralNet\Layers\Dense;
use Rubix\ML\NeuralNet\Layers\Activation;
use Rubix\ML\NeuralNet\ActivationFunctions\ReLU;
use Rubix\ML\NeuralNet\Optimizers\Adam;
use Rubix\ML\NeuralNet\CostFunctions\LeastSquares;
use Rubix\ML\PersistentModel;
use Rubix\ML\Persisters\Filesystem;
use Rubix\ML\Pipeline;
use Rubix\ML\Transformers\NumericStringConverter;
use Rubix\ML\Transformers\ZScaleStandardizer;
use Rubix\ML\Datasets\Labeled;
use Rubix\ML\Datasets\Unlabeled;
use Rubix\ML\CrossValidation\Metrics\RSquared;
use Rubix\ML\Extractors\CSV;

echo "<h3>MLP Regressor — Neural Network</h3>";
echo "Predicts how many days until the patient's next visit<br><br>";

// load and cast labels to float
$raw = Labeled::fromIterator(new CSV('data/dental_regressor.csv', true))
    ->apply(new NumericStringConverter());
$dataset = new Labeled($raw->samples(), array_map('floatval', $raw->labels()));

[$training, $testing] = $dataset->split(0.8);

// 2-layer neural net: 64 → 32, Adam optimizer, LeastSquares loss, 300 epochs
$estimator = new PersistentModel(
    new Pipeline(
        [
            new NumericStringConverter(),
            new ZScaleStandardizer(),
        ],
        new MLPRegressor(
            [
                new Dense(64),
                new Activation(new ReLU()),
                new Dense(32),
                new Activation(new ReLU()),
            ],
            32,
            new Adam(0.001),
            1e-4,
            300,
            1e-4,
            10,
            0.1,
            new LeastSquares()
        )
    ),
    new Filesystem('dental_mlp_regressor_model.rbx', true)
);

$estimator->train($training);
echo "Training done.<br>";

$predictions = $estimator->predict($testing);
$metric = new RSquared();
$splitR2 = $metric->score($predictions, $testing->labels());
echo "R² Score: " . round($splitR2, 4) . "<br>";

// one sample prediction vs actual
$sample = $testing->sample(0);
$unlabeled = Unlabeled::build([$sample]);
$prediction = $estimator->predict($unlabeled)[0];
echo "Sample — Actual: " . round($testing->label(0), 2) . " days | Predicted: " . round($prediction, 2) . " days<br><br>";

// 5-fold cross-validation
echo "5-Fold Cross-Validation:<br>";

$fullRaw = Labeled::fromIterator(new CSV('data/dental_regressor.csv', true))
    ->apply(new NumericStringConverter());
$fullDataset = new Labeled($fullRaw->samples(), array_map('floatval', $fullRaw->labels()));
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
        new MLPRegressor(
            [new Dense(64), new Activation(new ReLU()), new Dense(32), new Activation(new ReLU())],
            32, new Adam(0.001), 1e-4, 300, 1e-4, 10, 0.1, new LeastSquares()
        )
    );

    $foldModel->train($trainFold);
    $foldScore = $metric->score($foldModel->predict($testFold), $testFold->labels());
    $scores[] = $foldScore;
    echo "Fold " . ($i + 1) . ": " . round($foldScore, 4) . "<br>";
}

$avg = array_sum($scores) / count($scores);
echo "<br>Average CV R²: " . round($avg, 4) . "<br>";
echo "<br><a href='index.html'>Back</a>";
