/**
 * worker.js - Background Web Worker for Random Forest Training and Auto-Tuning
 */

// Import dependent scripts if running inside a standard Web Worker
if (typeof importScripts === 'function') {
    try {
        importScripts('forest.js', 'metrics.js');
    } catch (e) {
        console.warn('Worker importScripts fallback or error:', e);
    }
}

self.onmessage = function (e) {
    const { action, payload } = e.data;

    if (action === 'train') {
        runTraining(payload);
    } else if (action === 'autotune') {
        runAutoTune(payload);
    }
};

function runTraining(payload) {
    const {
        X_train,
        y_train,
        X_test,
        y_test,
        featureNames,
        classes,
        hyperparams,
        datasetInfo
    } = payload;

    const rf = new self.RandomForestClassifier({
        nEstimators: parseInt(hyperparams.nEstimators, 10) || 50,
        maxDepth: hyperparams.maxDepth !== null ? parseInt(hyperparams.maxDepth, 10) : 12,
        minSamplesSplit: parseInt(hyperparams.minSamplesSplit, 10) || 2,
        maxFeatures: hyperparams.maxFeatures || 'sqrt',
        balancedBootstrap: !!hyperparams.balancedBootstrap,
        randomSeed: parseInt(hyperparams.randomSeed, 10) || 42
    });

    // Fit with progress updates
    rf.fit(X_train, y_train, featureNames, (percent, currentTree, totalTrees) => {
        self.postMessage({
            type: 'progress',
            percent,
            message: `Constructing decision tree ${currentTree} of ${totalTrees}...`
        });
    });

    self.postMessage({
        type: 'progress',
        percent: 92,
        message: 'Evaluating test set predictions and convergence curve...'
    });

    // Test set predictions and probabilities
    const { predictions, probabilities } = rf.predictBatch(X_test);

    // Cumulative accuracy curve
    const cumulativeCurve = rf.evaluateCumulativeAccuracy(X_test, y_test);

    self.postMessage({
        type: 'progress',
        percent: 96,
        message: 'Calculating permutation feature importance...'
    });

    // Primary evaluation
    const initialEval = self.ModelEvaluator.evaluate(
        y_test,
        predictions,
        probabilities,
        classes,
        rf.oobScore,
        rf.featureImportances,
        datasetInfo
    );

    // Permutation importance on test set
    const permImportance = rf.computePermutationImportance(X_test, y_test, initialEval.accuracy);

    // Final evaluation with both MDI and Permutation importance
    const finalEval = self.ModelEvaluator.evaluate(
        y_test,
        predictions,
        probabilities,
        classes,
        rf.oobScore,
        permImportance, // highlights permutation importance in conclusion
        datasetInfo
    );

    self.postMessage({
        type: 'success',
        result: {
            metrics: finalEval,
            cumulativeCurve,
            impurityImportance: rf.featureImportances,
            permutationImportance: permImportance,
            serializedModel: rf.toJSON(),
            classes: rf.classes,
            featureNames: rf.featureNames
        }
    });
}

function runAutoTune(payload) {
    const {
        X_train,
        y_train,
        X_test,
        y_test,
        featureNames,
        classes,
        datasetInfo,
        balancedBootstrapDefault
    } = payload;

    // Search grid of representative candidate configurations
    const searchGrid = [
        { nEstimators: 25, maxDepth: 8,  minSamplesSplit: 5, maxFeatures: 'sqrt', balancedBootstrap: false },
        { nEstimators: 35, maxDepth: 12, minSamplesSplit: 2, maxFeatures: 'sqrt', balancedBootstrap: false },
        { nEstimators: 35, maxDepth: 12, minSamplesSplit: 2, maxFeatures: 'sqrt', balancedBootstrap: true },
        { nEstimators: 45, maxDepth: 16, minSamplesSplit: 2, maxFeatures: 'log2', balancedBootstrap: balancedBootstrapDefault },
        { nEstimators: 50, maxDepth: 14, minSamplesSplit: 4, maxFeatures: 'sqrt', balancedBootstrap: balancedBootstrapDefault },
        { nEstimators: 60, maxDepth: 18, minSamplesSplit: 2, maxFeatures: 'all',  balancedBootstrap: balancedBootstrapDefault }
    ];

    let bestScore = -1;
    let bestParams = searchGrid[0];
    const totalRuns = searchGrid.length;

    for (let i = 0; i < totalRuns; i++) {
        const config = searchGrid[i];
        const pct = Math.round(((i + 1) / totalRuns) * 80);

        self.postMessage({
            type: 'progress',
            percent: pct,
            message: `Auto-Tuning candidate ${i + 1}/${totalRuns}: Trees=${config.nEstimators}, Depth=${config.maxDepth}, Split=${config.minSamplesSplit}, Feat=${config.maxFeatures}, Balanced=${config.balancedBootstrap}...`
        });

        const rfCandidate = new self.RandomForestClassifier({
            nEstimators: config.nEstimators,
            maxDepth: config.maxDepth,
            minSamplesSplit: config.minSamplesSplit,
            maxFeatures: config.maxFeatures,
            balancedBootstrap: config.balancedBootstrap,
            randomSeed: 42 + i * 17
        });

        rfCandidate.fit(X_train, y_train, featureNames);
        const score = rfCandidate.oobScore !== null ? rfCandidate.oobScore : 0;

        if (score > bestScore) {
            bestScore = score;
            bestParams = config;
        }
    }

    self.postMessage({
        type: 'progress',
        percent: 85,
        message: `Auto-Tune found best configuration (OOB Score: ${(bestScore * 100).toFixed(2)}%). Training final model...`
    });

    // Train final model with the optimal parameters
    runTraining({
        X_train,
        y_train,
        X_test,
        y_test,
        featureNames,
        classes,
        hyperparams: bestParams,
        datasetInfo
    });
}
