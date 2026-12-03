/**
 * metrics.js - Model Evaluation Metrics, Confusion Matrix, ROC-AUC, and Dynamic Findings
 */

class ModelEvaluator {
    // Compute comprehensive classification metrics
    static evaluate(yTrue, yPred, yProbs, classes, oobScore = null, featureImportances = [], datasetInfo = {}) {
        const N = yTrue.length;
        const K = classes.length;
        const strClasses = classes.map(String);

        // Class index lookup
        const classMap = {};
        strClasses.forEach((c, idx) => { classMap[c] = idx; });

        // Build Confusion Matrix [actual][predicted]
        const matrix = Array.from({ length: K }, () => Array(K).fill(0));
        let totalCorrect = 0;
        const testClassCounts = {};

        for (let i = 0; i < N; i++) {
            const actual = String(yTrue[i]);
            const pred = String(yPred[i]);
            const actIdx = classMap[actual];
            const predIdx = classMap[pred];

            testClassCounts[actual] = (testClassCounts[actual] || 0) + 1;

            if (actIdx !== undefined && predIdx !== undefined) {
                matrix[actIdx][predIdx]++;
            }
            if (actual === pred) {
                totalCorrect++;
            }
        }

        // Overall Accuracy
        const accuracy = N > 0 ? (totalCorrect / N) : 0;

        // Baseline Majority-Class Accuracy
        let maxClassCount = 0;
        let majorityClass = strClasses[0];
        for (const c of strClasses) {
            const cnt = testClassCounts[c] || 0;
            if (cnt > maxClassCount) {
                maxClassCount = cnt;
                majorityClass = c;
            }
        }
        const baselineAccuracy = N > 0 ? (maxClassCount / N) : 0;

        // Per-class Metrics (Precision, Recall, F1, Support)
        const perClass = {};
        let sumPrecision = 0;
        let sumRecall = 0;
        let sumF1 = 0;

        for (let i = 0; i < K; i++) {
            const c = strClasses[i];
            const tp = matrix[i][i];
            let fp = 0;
            let fn = 0;

            for (let r = 0; r < K; r++) {
                if (r !== i) fp += matrix[r][i];
            }
            for (let col = 0; col < K; col++) {
                if (col !== i) fn += matrix[i][col];
            }

            const support = tp + fn;
            const precision = (tp + fp) > 0 ? (tp / (tp + fp)) : 0;
            const recall = (tp + fn) > 0 ? (tp / (tp + fn)) : 0;
            const f1 = (precision + recall) > 0 ? (2 * precision * recall / (precision + recall)) : 0;

            perClass[c] = {
                className: c,
                precision,
                recall,
                f1,
                support,
                tp,
                fp,
                fn
            };

            sumPrecision += precision;
            sumRecall += recall;
            sumF1 += f1;
        }

        const macroPrecision = sumPrecision / K;
        const macroRecall = sumRecall / K;
        const macroF1 = sumF1 / K;

        // ROC Curve and AUC (Binary classification)
        let rocData = null;
        if (K === 2 && yProbs && yProbs.length > 0) {
            rocData = ModelEvaluator.computeBinaryROC(yTrue, yProbs, strClasses);
        }

        // Identify strongest and weakest classes
        let weakestClass = strClasses[0];
        let strongestClass = strClasses[0];
        let minRecall = 1.0;
        let maxRecall = -1.0;

        for (const c of strClasses) {
            const rec = perClass[c].recall;
            if (rec < minRecall) {
                minRecall = rec;
                weakestClass = c;
            }
            if (rec > maxRecall) {
                maxRecall = rec;
                strongestClass = c;
            }
        }

        // Severe imbalance warning indicator
        const hasImbalanceWarning = (accuracy - macroF1) >= 0.10 || (datasetInfo.isImbalanced === true);

        // Generate dynamic conclusion text
        const conclusionText = ModelEvaluator.generateConclusion({
            accuracy,
            baselineAccuracy,
            macroF1,
            macroPrecision,
            macroRecall,
            oobScore,
            perClass,
            weakestClass,
            strongestClass,
            featureImportances,
            hasImbalanceWarning,
            datasetInfo,
            totalTestSamples: N,
            classes: strClasses
        });

        return {
            accuracy,
            baselineAccuracy,
            macroPrecision,
            macroRecall,
            macroF1,
            oobScore,
            perClass,
            confusionMatrix: {
                classes: strClasses,
                matrix
            },
            rocData,
            weakestClass,
            strongestClass,
            hasImbalanceWarning,
            conclusionText
        };
    }

    // Binary ROC and AUC computation
    static computeBinaryROC(yTrue, yProbs, classes) {
        // Assume positive class is classes[1] or '1'
        const positiveClass = classes.includes('1') ? '1' : classes[1];
        const scores = [];

        for (let i = 0; i < yTrue.length; i++) {
            const isPos = String(yTrue[i]) === positiveClass ? 1 : 0;
            const prob = (yProbs[i] && yProbs[i][positiveClass] !== undefined) ? yProbs[i][positiveClass] : 0;
            scores.push({ isPos, prob });
        }

        // Sort descending by predicted probability
        scores.sort((a, b) => b.prob - a.prob);

        const totalPos = scores.reduce((sum, item) => sum + item.isPos, 0);
        const totalNeg = scores.length - totalPos;

        if (totalPos === 0 || totalNeg === 0) {
            return {
                points: [{ x: 0, y: 0 }, { x: 1, y: 1 }],
                auc: 0.5,
                positiveClass
            };
        }

        const points = [{ x: 0, y: 0 }];
        let tp = 0;
        let fp = 0;
        let auc = 0;
        let prevFPR = 0;
        let prevTPR = 0;

        for (let i = 0; i < scores.length; i++) {
            if (scores[i].isPos === 1) {
                tp++;
            } else {
                fp++;
            }

            const fpr = fp / totalNeg;
            const tpr = tp / totalPos;

            // Trapezoidal rule for AUC
            auc += (fpr - prevFPR) * (tpr + prevTPR) / 2;
            prevFPR = fpr;
            prevTPR = tpr;

            points.push({ x: fpr, y: tpr });
        }

        return {
            points,
            auc: Math.min(1.0, Math.max(0.0, auc)),
            positiveClass
        };
    }

    // Auto-generate dynamic conclusion strictly from live computed results
    static generateConclusion(data) {
        const accPct = (data.accuracy * 100).toFixed(1);
        const basePct = (data.baselineAccuracy * 100).toFixed(1);
        const f1Pct = (data.macroF1 * 100).toFixed(1);
        const oobPct = data.oobScore !== null ? `${(data.oobScore * 100).toFixed(1)}%` : 'N/A';
        const topFeature = (data.featureImportances && data.featureImportances.length > 0) ? data.featureImportances[0] : null;
        const topFeatureName = topFeature ? topFeature.feature : 'Primary Feature';
        const topFeaturePct = topFeature ? (topFeature.importance * 100).toFixed(1) : '0';

        const weakest = data.perClass[data.weakestClass];
        const weakestRecPct = weakest ? (weakest.recall * 100).toFixed(1) : '0';
        const strongest = data.perClass[data.strongestClass];
        const strongestRecPct = strongest ? (strongest.recall * 100).toFixed(1) : '0';

        let deltaText = '';
        const diff = (data.accuracy - data.baselineAccuracy) * 100;
        if (diff > 0.5) {
            deltaText = `outperforming the naive majority-class baseline (${basePct}%) by +${diff.toFixed(1)}%`;
        } else if (diff < -0.5) {
            deltaText = `trailing the naive baseline (${basePct}%) by ${Math.abs(diff).toFixed(1)}%`;
        } else {
            deltaText = `matching the majority-class baseline (${basePct}%)`;
        }

        let imbalanceSentence = '';
        if (data.hasImbalanceWarning) {
            imbalanceSentence = ` Notably, the test accuracy (${accPct}%) exceeds the Macro-F1 score (${f1Pct}%), highlighting class imbalance where the minority class '${data.weakestClass}' achieved ${weakestRecPct}% recall; enabling the 'Class-balanced bootstrap' option helps elevate minority recall.`;
        } else {
            imbalanceSentence = ` Both accuracy and Macro-F1 (${f1Pct}%) exhibit strong parity across all ${data.classes.length} classes, indicating uniform generalization without minority class suppression.`;
        }

        return `The trained Random Forest model was evaluated on ${data.totalTestSamples} unseen test samples across ${data.classes.length} classes, reaching ${accPct}% test accuracy (${deltaText}) and an Out-Of-Bag (OOB) score of ${oobPct}. Impurity and permutation rankings isolate '${topFeatureName}' as the most influential predictor (${topFeaturePct}% importance). Class '${data.strongestClass}' achieved the highest classification fidelity (${strongestRecPct}% recall), whereas '${data.weakestClass}' was the most challenging (${weakestRecPct}% recall).${imbalanceSentence}`;
    }
}

if (typeof module !== 'undefined' && module.exports) {
    module.exports = { ModelEvaluator };
} else if (typeof self !== 'undefined') {
    self.ModelEvaluator = ModelEvaluator;
}
