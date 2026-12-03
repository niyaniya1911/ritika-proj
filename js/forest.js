/**
 * forest.js - From-scratch Random Forest Classifier in Vanilla JavaScript
 * CART Decision Trees, Gini Impurity, Bagging with Balanced Bootstrap,
 * Seeded Mulberry32 PRNG, Out-of-Bag (OOB) scoring, Feature Importances.
 */

class SeededRandom {
    constructor(seed = 42) {
        this.seed = seed >>> 0;
    }

    // Mulberry32 32-bit PRNG
    next() {
        let t = (this.seed += 0x6D2B79F5);
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    }

    // Integer in range [min, max]
    nextInt(min, max) {
        return Math.floor(this.next() * (max - min + 1)) + min;
    }

    // Sample k distinct elements from array
    sampleSubset(array, k) {
        const arr = array.slice();
        for (let i = arr.length - 1; i > 0; i--) {
            const j = Math.floor(this.next() * (i + 1));
            [arr[i], arr[j]] = [arr[j], arr[i]];
        }
        return arr.slice(0, k);
    }
}

class DecisionTreeNode {
    constructor(options = {}) {
        this.isLeaf = options.isLeaf || false;
        this.featureIndex = options.featureIndex !== undefined ? options.featureIndex : null;
        this.featureName = options.featureName || null;
        this.threshold = options.threshold !== undefined ? options.threshold : null;
        this.left = options.left || null;
        this.right = options.right || null;
        this.prediction = options.prediction !== undefined ? options.prediction : null;
        this.probabilities = options.probabilities || {};
        this.classCounts = options.classCounts || {};
        this.samples = options.samples || 0;
        this.impurity = options.impurity || 0;
    }
}

class DecisionTreeClassifier {
    constructor(options = {}) {
        this.maxDepth = options.maxDepth !== undefined ? options.maxDepth : 12;
        this.minSamplesSplit = options.minSamplesSplit || 2;
        this.maxFeatures = options.maxFeatures || 'sqrt'; // 'sqrt', 'log2', 'all', or number
        this.rng = options.rng || new SeededRandom(42);
        this.root = null;
        this.featureImportances = {}; // MDI Gini gain accumulator
    }

    // Compute Gini impurity from class counts
    static computeGini(classCounts, totalSamples) {
        if (totalSamples === 0) return 0;
        let sumSquared = 0;
        for (const c in classCounts) {
            const p = classCounts[c] / totalSamples;
            sumSquared += p * p;
        }
        return 1.0 - sumSquared;
    }

    // Compute counts and majority class
    static getClassDistribution(y, indices) {
        const counts = {};
        for (let i = 0; i < indices.length; i++) {
            const label = y[indices[i]];
            counts[label] = (counts[label] || 0) + 1;
        }
        let majorityClass = null;
        let maxCount = -1;
        for (const c in counts) {
            if (counts[c] > maxCount) {
                maxCount = counts[c];
                majorityClass = c;
            }
        }
        const probs = {};
        const total = indices.length;
        for (const c in counts) {
            probs[c] = counts[c] / total;
        }
        return { counts, majorityClass, probs, total };
    }

    fit(X, y, featureNames, indices = null) {
        if (!indices) {
            indices = Array.from({ length: X.length }, (_, i) => i);
        }
        const numFeatures = X[0].length;
        this.featureImportances = {};
        for (let j = 0; j < numFeatures; j++) {
            this.featureImportances[j] = 0;
        }

        this.root = this._buildTree(X, y, indices, 0, numFeatures, featureNames);
        return this;
    }

    _determineSubsetSize(numFeatures) {
        if (typeof this.maxFeatures === 'number') {
            return Math.min(numFeatures, Math.max(1, Math.floor(this.maxFeatures)));
        }
        if (this.maxFeatures === 'log2') {
            return Math.max(1, Math.floor(Math.log2(numFeatures)));
        }
        if (this.maxFeatures === 'all') {
            return numFeatures;
        }
        // Default 'sqrt'
        return Math.max(1, Math.floor(Math.sqrt(numFeatures)));
    }

    _buildTree(X, y, indices, depth, numFeatures, featureNames) {
        const { counts, majorityClass, probs, total } = DecisionTreeClassifier.getClassDistribution(y, indices);
        const currentImpurity = DecisionTreeClassifier.computeGini(counts, total);

        // Stopping criteria
        const isPure = Object.keys(counts).length <= 1;
        const reachedMaxDepth = this.maxDepth !== null && depth >= this.maxDepth;
        const cannotSplit = indices.length < this.minSamplesSplit;

        if (isPure || reachedMaxDepth || cannotSplit) {
            return new DecisionTreeNode({
                isLeaf: true,
                prediction: majorityClass,
                probabilities: probs,
                classCounts: counts,
                samples: total,
                impurity: currentImpurity
            });
        }

        // Randomly select subset of features
        const subsetSize = this._determineSubsetSize(numFeatures);
        const allFeatureIndices = Array.from({ length: numFeatures }, (_, i) => i);
        const selectedFeatures = this.rng.sampleSubset(allFeatureIndices, subsetSize);

        let bestGain = 0;
        let bestFeature = null;
        let bestThreshold = null;

        for (const fIdx of selectedFeatures) {
            // Sort samples by feature value
            const pairs = indices.map(i => ({ idx: i, val: X[i][fIdx], label: y[i] }))
                                 .sort((a, b) => a.val - b.val);

            const leftCounts = {};
            const rightCounts = Object.assign({}, counts);
            let leftTotal = 0;
            let rightTotal = total;

            for (let i = 0; i < pairs.length - 1; i++) {
                const item = pairs[i];
                leftCounts[item.label] = (leftCounts[item.label] || 0) + 1;
                rightCounts[item.label]--;
                leftTotal++;
                rightTotal--;

                // Evaluate split only at boundaries between distinct values
                if (item.val === pairs[i + 1].val) continue;

                const leftGini = DecisionTreeClassifier.computeGini(leftCounts, leftTotal);
                const rightGini = DecisionTreeClassifier.computeGini(rightCounts, rightTotal);
                const weightedGini = (leftTotal / total) * leftGini + (rightTotal / total) * rightGini;
                const gain = currentImpurity - weightedGini;

                if (gain > bestGain) {
                    bestGain = gain;
                    bestFeature = fIdx;
                    bestThreshold = (item.val + pairs[i + 1].val) / 2;
                }
            }
        }

        // If no split produces positive Gini gain, return leaf
        if (bestGain <= 1e-7 || bestFeature === null) {
            return new DecisionTreeNode({
                isLeaf: true,
                prediction: majorityClass,
                probabilities: probs,
                classCounts: counts,
                samples: total,
                impurity: currentImpurity
            });
        }

        // Partition samples for best split
        const bestLeftIndices = [];
        const bestRightIndices = [];
        for (let i = 0; i < indices.length; i++) {
            const rowIdx = indices[i];
            if (X[rowIdx][bestFeature] <= bestThreshold) {
                bestLeftIndices.push(rowIdx);
            } else {
                bestRightIndices.push(rowIdx);
            }
        }

        // Accumulate Gini importance: N_node * gain
        this.featureImportances[bestFeature] = (this.featureImportances[bestFeature] || 0) + (total * bestGain);

        const leftNode = this._buildTree(X, y, bestLeftIndices, depth + 1, numFeatures, featureNames);
        const rightNode = this._buildTree(X, y, bestRightIndices, depth + 1, numFeatures, featureNames);

        return new DecisionTreeNode({
            isLeaf: false,
            featureIndex: bestFeature,
            featureName: featureNames ? featureNames[bestFeature] : `Feature_${bestFeature}`,
            threshold: bestThreshold,
            left: leftNode,
            right: rightNode,
            prediction: majorityClass,
            probabilities: probs,
            classCounts: counts,
            samples: total,
            impurity: currentImpurity
        });
    }

    predictSample(x, node = this.root) {
        if (node.isLeaf) {
            return { prediction: node.prediction, probabilities: node.probabilities };
        }
        if (x[node.featureIndex] <= node.threshold) {
            return this.predictSample(x, node.left);
        } else {
            return this.predictSample(x, node.right);
        }
    }
}

class RandomForestClassifier {
    constructor(options = {}) {
        this.nEstimators = options.nEstimators || 50;
        this.maxDepth = options.maxDepth !== undefined ? options.maxDepth : 12;
        this.minSamplesSplit = options.minSamplesSplit || 2;
        this.maxFeatures = options.maxFeatures || 'sqrt';
        this.balancedBootstrap = options.balancedBootstrap || false;
        this.randomSeed = options.randomSeed !== undefined ? options.randomSeed : 42;
        this.rng = new SeededRandom(this.randomSeed);

        this.trees = [];
        this.treeOOBIndices = [];
        this.classes = [];
        this.featureNames = [];
        this.featureImportances = []; // Impurity-based (MDI)
        this.oobScore = null;
    }

    // Bootstrap sampling: standard or balanced
    _generateBootstrapSample(y, N) {
        const sampledIndices = [];
        const inBagSet = new Uint8Array(N);

        if (!this.balancedBootstrap) {
            // Standard uniform bootstrap with replacement
            for (let i = 0; i < N; i++) {
                const idx = this.rng.nextInt(0, N - 1);
                sampledIndices.push(idx);
                inBagSet[idx] = 1;
            }
        } else {
            // Class-balanced bootstrap: sample with inverse-frequency weighting
            const classToIndices = {};
            for (let i = 0; i < N; i++) {
                const c = y[i];
                if (!classToIndices[c]) classToIndices[c] = [];
                classToIndices[c].push(i);
            }
            const classes = Object.keys(classToIndices);
            // Inversely proportional smoothed target distribution
            const classWeights = {};
            let totalWeight = 0;
            for (const c of classes) {
                // Square root smoothing prevents minority class from overwhelming precision
                const w = Math.sqrt(N / classToIndices[c].length);
                classWeights[c] = w;
                totalWeight += w;
            }

            for (const c of classes) {
                const pool = classToIndices[c];
                const poolLen = pool.length;
                const nAlloc = Math.max(1, Math.round(N * (classWeights[c] / totalWeight)));
                for (let k = 0; k < nAlloc && sampledIndices.length < N; k++) {
                    const chosen = pool[this.rng.nextInt(0, poolLen - 1)];
                    sampledIndices.push(chosen);
                    inBagSet[chosen] = 1;
                }
            }
            // Fill remainder if needed
            while (sampledIndices.length < N) {
                const idx = this.rng.nextInt(0, N - 1);
                sampledIndices.push(idx);
                inBagSet[idx] = 1;
            }
        }

        const oobIndices = [];
        for (let i = 0; i < N; i++) {
            if (inBagSet[i] === 0) {
                oobIndices.push(i);
            }
        }

        return { sampledIndices, oobIndices };
    }

    fit(X, y, featureNames, onProgress = null) {
        const N = X.length;
        this.featureNames = featureNames || Array.from({ length: X[0].length }, (_, i) => `Feature_${i}`);
        this.classes = Array.from(new Set(y)).sort();
        this.trees = [];
        this.treeOOBIndices = [];

        const accumulatedImportance = {};
        for (let j = 0; j < this.featureNames.length; j++) {
            accumulatedImportance[j] = 0;
        }

        // Build trees
        for (let t = 0; t < this.nEstimators; t++) {
            const { sampledIndices, oobIndices } = this._generateBootstrapSample(y, N);
            this.treeOOBIndices.push(oobIndices);

            // Give each tree a distinct derived seed from the master PRNG
            const treeSeed = this.rng.nextInt(1, 2147483647);
            const treeRng = new SeededRandom(treeSeed);

            const tree = new DecisionTreeClassifier({
                maxDepth: this.maxDepth,
                minSamplesSplit: this.minSamplesSplit,
                maxFeatures: this.maxFeatures,
                rng: treeRng
            });

            tree.fit(X, y, this.featureNames, sampledIndices);
            this.trees.push(tree);

            // Accumulate MDI
            for (let j = 0; j < this.featureNames.length; j++) {
                accumulatedImportance[j] += (tree.featureImportances[j] || 0);
            }

            if (onProgress) {
                const percent = Math.round(((t + 1) / this.nEstimators) * 100);
                onProgress(percent, t + 1, this.nEstimators);
            }
        }

        // Normalize impurity importances
        let totalImp = 0;
        for (let j = 0; j < this.featureNames.length; j++) {
            totalImp += accumulatedImportance[j];
        }
        this.featureImportances = this.featureNames.map((name, j) => ({
            feature: name,
            index: j,
            importance: totalImp > 0 ? (accumulatedImportance[j] / totalImp) : (1.0 / this.featureNames.length)
        })).sort((a, b) => b.importance - a.importance);

        // Compute OOB Accuracy
        this.oobScore = this._computeOOBScore(X, y);

        return this;
    }

    _computeOOBScore(X, y) {
        const N = X.length;
        const oobVotes = Array.from({ length: N }, () => ({}));
        let oobEvaluatedCount = 0;
        let oobCorrectCount = 0;

        for (let t = 0; t < this.trees.length; t++) {
            const tree = this.trees[t];
            const oobIndices = this.treeOOBIndices[t];
            for (let k = 0; k < oobIndices.length; k++) {
                const idx = oobIndices[k];
                const res = tree.predictSample(X[idx]);
                const pred = res.prediction;
                oobVotes[idx][pred] = (oobVotes[idx][pred] || 0) + 1;
            }
        }

        for (let i = 0; i < N; i++) {
            const votes = oobVotes[i];
            const classesInVote = Object.keys(votes);
            if (classesInVote.length > 0) {
                oobEvaluatedCount++;
                let bestClass = null;
                let maxV = -1;
                for (const c of classesInVote) {
                    if (votes[c] > maxV) {
                        maxV = votes[c];
                        bestClass = c;
                    }
                }
                if (String(bestClass) === String(y[i])) {
                    oobCorrectCount++;
                }
            }
        }

        return oobEvaluatedCount > 0 ? (oobCorrectCount / oobEvaluatedCount) : null;
    }

    predictSampleProbabilities(x) {
        const totalVotes = {};
        for (const c of this.classes) {
            totalVotes[c] = 0;
        }

        for (let t = 0; t < this.trees.length; t++) {
            const res = this.trees[t].predictSample(x);
            for (const c in res.probabilities) {
                totalVotes[c] = (totalVotes[c] || 0) + res.probabilities[c];
            }
        }

        const n = this.trees.length;
        const probs = {};
        for (const c of this.classes) {
            probs[c] = totalVotes[c] / n;
        }
        return probs;
    }

    predictSample(x) {
        const probs = this.predictSampleProbabilities(x);
        let bestClass = this.classes[0];
        let maxP = -1;
        for (const c of this.classes) {
            if (probs[c] > maxP) {
                maxP = probs[c];
                bestClass = c;
            }
        }
        return { prediction: bestClass, probabilities: probs };
    }

    predictBatch(X) {
        const preds = [];
        const probsArr = [];
        for (let i = 0; i < X.length; i++) {
            const { prediction, probabilities } = this.predictSample(X[i]);
            preds.push(prediction);
            probsArr.push(probabilities);
        }
        return { predictions: preds, probabilities: probsArr };
    }

    // Cumulative test accuracy as number of trees grows from 1 to N
    evaluateCumulativeAccuracy(X_test, y_test) {
        const N = X_test.length;
        const cumulativeVotes = Array.from({ length: N }, () => ({}));
        const curve = [];

        for (let t = 0; t < this.trees.length; t++) {
            const tree = this.trees[t];
            let correct = 0;

            for (let i = 0; i < N; i++) {
                const res = tree.predictSample(X_test[i]);
                for (const c in res.probabilities) {
                    cumulativeVotes[i][c] = (cumulativeVotes[i][c] || 0) + res.probabilities[c];
                }

                // Determine current majority
                let bestClass = null;
                let maxV = -1;
                for (const c in cumulativeVotes[i]) {
                    if (cumulativeVotes[i][c] > maxV) {
                        maxV = cumulativeVotes[i][c];
                        bestClass = c;
                    }
                }
                if (String(bestClass) === String(y_test[i])) {
                    correct++;
                }
            }
            curve.push({
                treeCount: t + 1,
                accuracy: correct / N
            });
        }
        return curve;
    }

    // Permutation feature importance on test set
    computePermutationImportance(X_test, y_test, baselineAccuracy) {
        const N = X_test.length;
        const numFeatures = this.featureNames.length;
        const importanceResults = [];

        // Precompute baseline predictions
        const basePreds = [];
        for (let i = 0; i < N; i++) {
            basePreds.push(this.predictSample(X_test[i]).prediction);
        }

        // Permute each feature column independently
        for (let j = 0; j < numFeatures; j++) {
            const originalCol = [];
            for (let i = 0; i < N; i++) {
                originalCol.push(X_test[i][j]);
            }

            // Shuffle originalCol using our seeded PRNG
            const shuffledCol = originalCol.slice();
            for (let i = shuffledCol.length - 1; i > 0; i--) {
                const r = Math.floor(this.rng.next() * (i + 1));
                [shuffledCol[i], shuffledCol[r]] = [shuffledCol[r], shuffledCol[i]];
            }

            let correct = 0;
            let flips = 0;
            const singleRow = new Array(numFeatures);
            for (let i = 0; i < N; i++) {
                for (let k = 0; k < numFeatures; k++) {
                    singleRow[k] = (k === j) ? shuffledCol[i] : X_test[i][k];
                }
                const res = this.predictSample(singleRow);
                if (String(res.prediction) === String(y_test[i])) {
                    correct++;
                }
                if (String(res.prediction) !== String(basePreds[i])) {
                    flips++;
                }
            }

            const permutedAcc = correct / N;
            const accDrop = Math.max(0, baselineAccuracy - permutedAcc);
            const flipRate = flips / N;

            // Effective importance: primarily accuracy drop, augmented by prediction disruption
            const effectiveScore = accDrop > 0 ? (accDrop + 0.5 * flipRate) : flipRate;

            importanceResults.push({
                feature: this.featureNames[j],
                index: j,
                drop: effectiveScore
            });
        }

        // Normalize scores
        let totalDrop = 0;
        for (const item of importanceResults) {
            totalDrop += item.drop;
        }
        return importanceResults.map(item => ({
            feature: item.feature,
            index: item.index,
            rawDrop: item.drop,
            importance: totalDrop > 0 ? (item.drop / totalDrop) : (1.0 / numFeatures)
        })).sort((a, b) => b.importance - a.importance);
    }

    // Serialize model to JSON
    toJSON() {
        return {
            nEstimators: this.nEstimators,
            maxDepth: this.maxDepth,
            minSamplesSplit: this.minSamplesSplit,
            maxFeatures: this.maxFeatures,
            balancedBootstrap: this.balancedBootstrap,
            randomSeed: this.randomSeed,
            classes: this.classes,
            featureNames: this.featureNames,
            featureImportances: this.featureImportances,
            oobScore: this.oobScore,
            trees: this.trees.map(t => this._serializeNode(t.root))
        };
    }

    _serializeNode(node) {
        if (!node) return null;
        if (node.isLeaf) {
            return {
                isLeaf: true,
                prediction: node.prediction,
                probabilities: node.probabilities,
                samples: node.samples
            };
        }
        return {
            isLeaf: false,
            featureIndex: node.featureIndex,
            featureName: node.featureName,
            threshold: node.threshold,
            samples: node.samples,
            left: this._serializeNode(node.left),
            right: this._serializeNode(node.right)
        };
    }
}

// Make accessible in both Web Worker and Browser Window environments
if (typeof module !== 'undefined' && module.exports) {
    module.exports = { SeededRandom, DecisionTreeClassifier, RandomForestClassifier };
} else if (typeof self !== 'undefined') {
    self.SeededRandom = SeededRandom;
    self.DecisionTreeClassifier = DecisionTreeClassifier;
    self.RandomForestClassifier = RandomForestClassifier;
}
