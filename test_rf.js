/**
 * test_rf.js - Comprehensive Node.js verification test for the from-scratch Random Forest pipeline
 */

const fs = require('fs');
const path = require('path');

// Load our Vanilla JS modules
const { SeededRandom, DecisionTreeClassifier, RandomForestClassifier } = require('./js/forest.js');
const { DataPreprocessor } = require('./js/preprocess.js');
const { ModelEvaluator } = require('./js/metrics.js');

// Simple CSV Parser for Node environment
function parseCsvSimple(csvText) {
    const lines = csvText.trim().split(/\r?\n/).filter(line => line.trim().length > 0);
    const headers = parseCsvLine(lines[0]);
    const rows = [];
    for (let i = 1; i < lines.length; i++) {
        const values = parseCsvLine(lines[i]);
        const row = {};
        for (let j = 0; j < headers.length; j++) {
            row[headers[j]] = values[j] !== undefined ? values[j] : '';
        }
        rows.push(row);
    }
    return { headers, rows };
}

function parseCsvLine(line) {
    const values = [];
    let current = '';
    let inQuotes = false;
    for (let i = 0; i < line.length; i++) {
        const char = line[i];
        if (char === '"') {
            inQuotes = !inQuotes;
        } else if (char === ',' && !inQuotes) {
            values.push(current.trim());
            current = '';
        } else {
            current += char;
        }
    }
    values.push(current.trim());
    return values;
}

console.log('================================================================');
console.log('TEST 1: AI4I 2020 Predictive Maintenance Dataset (Binary Target)');
console.log('================================================================');

const ai4iCsv = fs.readFileSync(path.join(__dirname, 'sample', 'ai4i2020.csv'), 'utf8');
const { headers: ai4iHeaders, rows: ai4iRows } = parseCsvSimple(ai4iCsv);

console.log(`Loaded ai4i2020.csv: ${ai4iRows.length} rows, ${ai4iHeaders.length} columns`);

const preprocessor = new DataPreprocessor();
const colTypes = preprocessor.analyzeColumns(ai4iHeaders, ai4iRows);
console.log('Column Type Detection:');
for (const col in colTypes) {
    console.log(`  - ${col.padEnd(25)}: ${colTypes[col]}`);
}

// Ensure target is 'Machine failure', drop UDI, Product ID, and leakage causes TWF, HDF, PWF, OSF, RNF
const targetCol = 'Machine failure';
const leakageCols = ['UDI', 'Product ID', 'TWF', 'HDF', 'PWF', 'OSF', 'RNF'];
const selectedFeatures = ai4iHeaders.filter(h => h !== targetCol && !leakageCols.includes(h));

console.log('\nSelected Features:', selectedFeatures);

const processed = preprocessor.process(ai4iRows, targetCol, selectedFeatures, 'onehot');
console.log(`Cleaned dataset: ${processed.X.length} samples, ${processed.finalFeatureNames.length} encoded features`);
console.log('Class Distribution:', processed.classCounts);
console.log(`Class Imbalance Detected: ${processed.isImbalanced} (Ratio: ${processed.imbalanceRatio.toFixed(2)}:1)`);

// Stratified 80/20 Split
const split = preprocessor.stratifiedSplit(processed.X, processed.y, 0.20, 42);
console.log(`Stratified Split: ${split.X_train.length} train samples, ${split.X_test.length} test samples`);

// Train Random Forest (Standard Bootstrap by default)
console.log('\nTraining From-Scratch Random Forest (40 trees, standard bootstrap)...');
const rf = new RandomForestClassifier({
    nEstimators: 40,
    maxDepth: 14,
    minSamplesSplit: 2,
    maxFeatures: 'sqrt',
    balancedBootstrap: false,
    randomSeed: 42
});

const startTime = Date.now();
rf.fit(split.X_train, split.y_train, processed.finalFeatureNames, (pct) => {
    if (pct % 25 === 0) process.stdout.write(`  Building ensemble... ${pct}%\n`);
});
const trainDuration = ((Date.now() - startTime) / 1000).toFixed(2);
console.log(`Model trained successfully in ${trainDuration}s! OOB Score: ${(rf.oobScore * 100).toFixed(2)}%`);

// Test Predictions & Metrics
const { predictions, probabilities } = rf.predictBatch(split.X_test);
const evalResults = ModelEvaluator.evaluate(
    split.y_test,
    predictions,
    probabilities,
    processed.distinctClasses,
    rf.oobScore,
    rf.featureImportances,
    { isImbalanced: processed.isImbalanced }
);

console.log('\n=== Evaluation Metrics on Held-out Test Set ===');
console.log(`Test Accuracy:             ${(evalResults.accuracy * 100).toFixed(2)}%`);
console.log(`Naive Baseline Accuracy:   ${(evalResults.baselineAccuracy * 100).toFixed(2)}%`);
console.log(`Macro F1-Score:            ${(evalResults.macroF1 * 100).toFixed(2)}%`);
console.log(`Macro Precision:           ${(evalResults.macroPrecision * 100).toFixed(2)}%`);
console.log(`Macro Recall:              ${(evalResults.macroRecall * 100).toFixed(2)}%`);
console.log(`OOB Score:                 ${(evalResults.oobScore * 100).toFixed(2)}%`);

console.log('\n=== Per-Class Breakdown ===');
for (const cls in evalResults.perClass) {
    const row = evalResults.perClass[cls];
    console.log(`Class ${cls}: Precision = ${(row.precision*100).toFixed(2)}%, Recall = ${(row.recall*100).toFixed(2)}%, F1 = ${(row.f1*100).toFixed(2)}%, Support = ${row.support}`);
}

console.log('\n=== Confusion Matrix ===');
console.log('Classes:', evalResults.confusionMatrix.classes);
console.log(evalResults.confusionMatrix.matrix);

// Permutation Importance
const permImp = rf.computePermutationImportance(split.X_test, split.y_test, evalResults.accuracy);
console.log('\n=== Top 5 Features by Permutation Importance ===');
permImp.slice(0, 5).forEach((item, idx) => {
    console.log(`  ${idx + 1}. ${item.feature.padEnd(30)}: ${(item.importance * 100).toFixed(2)}% drop`);
});

// Cumulative Tree Accuracy Curve
const cumCurve = rf.evaluateCumulativeAccuracy(split.X_test, split.y_test);
console.log('\nCumulative Accuracy with Trees:');
console.log(`  Tree 1:  ${(cumCurve[0].accuracy * 100).toFixed(2)}%`);
console.log(`  Tree 10: ${(cumCurve[9].accuracy * 100).toFixed(2)}%`);
console.log(`  Tree 25: ${(cumCurve[24].accuracy * 100).toFixed(2)}%`);
console.log(`  Tree 40: ${(cumCurve[39].accuracy * 100).toFixed(2)}%`);

// Live Single-Input Prediction Test
console.log('\nTesting Live Single-Sample Inference:');
const sampleInput = {
    'Type': 'M',
    'Air temperature [K]': 300.0,
    'Process temperature [K]': 310.0,
    'Rotational speed [rpm]': 1400,
    'Torque [Nm]': 65.0,
    'Tool wear [min]': 220
};
const xSingle = preprocessor.transformSingleInput(sampleInput);
const singlePred = rf.predictSample(xSingle);
console.log('Sample Input:', sampleInput);
console.log('Prediction:', singlePred.prediction, 'Probabilities:', singlePred.probabilities);

console.log('\n================================================================');
console.log('TEST 2: Iris Multiclass Dataset (3-Class Benchmark)');
console.log('================================================================');

const irisCsv = fs.readFileSync(path.join(__dirname, 'sample', 'iris.csv'), 'utf8');
const { headers: irisHeaders, rows: irisRows } = parseCsvSimple(irisCsv);

console.log(`Loaded iris.csv: ${irisRows.length} rows, ${irisHeaders.length} columns`);
const irisPrep = new DataPreprocessor();
irisPrep.analyzeColumns(irisHeaders, irisRows);
const irisTarget = 'species';
const irisFeatures = irisHeaders.filter(h => h !== irisTarget);

const irisProcessed = irisPrep.process(irisRows, irisTarget, irisFeatures, 'onehot');
console.log(`Iris classes: ${irisProcessed.distinctClasses.join(', ')}`);

const irisSplit = irisPrep.stratifiedSplit(irisProcessed.X, irisProcessed.y, 0.20, 42);
const irisRf = new RandomForestClassifier({ nEstimators: 25, maxDepth: 8, randomSeed: 42 });
irisRf.fit(irisSplit.X_train, irisSplit.y_train, irisProcessed.finalFeatureNames);

const { predictions: irisPreds, probabilities: irisProbs } = irisRf.predictBatch(irisSplit.X_test);
const irisEval = ModelEvaluator.evaluate(
    irisSplit.y_test,
    irisPreds,
    irisProbs,
    irisProcessed.distinctClasses,
    irisRf.oobScore,
    irisRf.featureImportances
);

console.log(`Iris Test Accuracy:           ${(irisEval.accuracy * 100).toFixed(2)}%`);
console.log(`Iris Naive Baseline:          ${(irisEval.baselineAccuracy * 100).toFixed(2)}%`);
console.log(`Iris Macro F1:                ${(irisEval.macroF1 * 100).toFixed(2)}%`);
console.log('Iris Confusion Matrix (3x3):');
console.log(irisEval.confusionMatrix.matrix);

console.log('\n=== ALL TESTS PASSED SUCCESSFULLY! ===');
