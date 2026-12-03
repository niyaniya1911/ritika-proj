/**
 * preprocess.js - Data Cleaning, Imputation, Encoding, and Stratified Splitting
 */

class PreprocessPRNG {
    constructor(seed = 42) {
        this.seed = seed >>> 0;
    }
    next() {
        let t = (this.seed += 0x6D2B79F5);
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    }
}

class DataPreprocessor {
    constructor() {
        this.rawHeaders = [];
        this.rawRows = [];
        this.targetColumn = null;
        this.featureColumns = [];
        this.columnTypes = {}; // 'numeric' | 'categorical' | 'id'
        this.cleaningStats = {
            initialRowCount: 0,
            duplicatesRemoved: 0,
            imputedCells: 0,
            encodedColumns: []
        };
        this.imputationRules = {}; // column -> median or mode
        this.categoryMaps = {};    // column -> { rawValue: encodedValue }
        this.targetMap = {};      // rawTarget -> string/label
        this.targetInverseMap = {};
        this.classCounts = {};
        this.imbalanceRatio = 1.0;
        this.isImbalanced = false;
        this.featureStats = {};   // min, max, median, unique values for dynamic inputs
        this.finalFeatureNames = [];
    }

    // Identify column types and detect ID-like columns
    analyzeColumns(headers, rows) {
        this.rawHeaders = headers;
        this.rawRows = rows;
        this.columnTypes = {};

        const numRows = rows.length;

        for (const col of headers) {
            let numericCount = 0;
            let validCount = 0;
            const uniqueValues = new Set();

            for (let i = 0; i < numRows; i++) {
                const val = rows[i][col];
                if (val !== undefined && val !== null && String(val).trim() !== '') {
                    validCount++;
                    uniqueValues.add(String(val).trim());
                    const numVal = Number(val);
                    if (!isNaN(numVal) && isFinite(numVal)) {
                        numericCount++;
                    }
                }
            }

            const isNumeric = validCount > 0 && (numericCount / validCount) >= 0.9;
            const isUniquePerColumn = uniqueValues.size >= Math.floor(validCount * 0.98) && validCount > 10;
            const isIdNamed = /^(id|udi|index|_id|row_id|uuid|ticket|passengerid)$/i.test(col.trim());

            if (isIdNamed || (isUniquePerColumn && !isNumeric)) {
                this.columnTypes[col] = 'id';
            } else if (isNumeric) {
                // If numeric with unique values equal to total rows, it could be row index/ID
                if (isUniquePerColumn && validCount > 100) {
                    this.columnTypes[col] = 'id';
                } else {
                    this.columnTypes[col] = 'numeric';
                }
            } else {
                this.columnTypes[col] = 'categorical';
            }
        }

        return this.columnTypes;
    }

    // Process data after user selects target and features
    process(rows, targetCol, selectedFeatures, encodingType = 'onehot') {
        this.targetColumn = targetCol;
        this.featureColumns = selectedFeatures;
        this.cleaningStats.initialRowCount = rows.length;
        this.cleaningStats.imputedCells = 0;
        this.cleaningStats.encodedColumns = [];
        this.imputationRules = {};
        this.categoryMaps = {};
        this.targetMap = {};
        this.targetInverseMap = {};
        this.featureStats = {};

        // 1. Remove duplicate rows based on selected features + target
        const seenRows = new Set();
        const deduplicatedRows = [];
        for (let i = 0; i < rows.length; i++) {
            const r = rows[i];
            // Skip completely empty rows
            const values = selectedFeatures.map(f => String(r[f]));
            values.push(String(r[targetCol]));
            const rowKey = values.join('|||');
            if (!seenRows.has(rowKey)) {
                seenRows.add(rowKey);
                deduplicatedRows.push(r);
            }
        }
        this.cleaningStats.duplicatesRemoved = rows.length - deduplicatedRows.length;
        const workingData = deduplicatedRows;

        // 2. Compute Imputation Values (Median for numeric, Mode for categorical)
        for (const col of selectedFeatures) {
            const isNum = this.columnTypes[col] === 'numeric';
            const validVals = [];
            const freqMap = {};

            for (let i = 0; i < workingData.length; i++) {
                const val = workingData[i][col];
                if (val !== undefined && val !== null && String(val).trim() !== '') {
                    if (isNum) {
                        const num = Number(val);
                        if (!isNaN(num) && isFinite(num)) {
                            validVals.push(num);
                        }
                    } else {
                        const sVal = String(val).trim();
                        validVals.push(sVal);
                        freqMap[sVal] = (freqMap[sVal] || 0) + 1;
                    }
                }
            }

            if (isNum) {
                validVals.sort((a, b) => a - b);
                let median = 0;
                if (validVals.length > 0) {
                    const mid = Math.floor(validVals.length / 2);
                    median = (validVals.length % 2 !== 0) ? validVals[mid] : (validVals[mid - 1] + validVals[mid]) / 2;
                }
                this.imputationRules[col] = median;

                const minVal = validVals.length > 0 ? validVals[0] : 0;
                const maxVal = validVals.length > 0 ? validVals[validVals.length - 1] : 1;
                this.featureStats[col] = {
                    type: 'numeric',
                    median: median,
                    min: minVal,
                    max: maxVal,
                    step: (maxVal - minVal) > 10 ? 1 : 0.01
                };
            } else {
                let mode = '';
                let maxF = -1;
                for (const k in freqMap) {
                    if (freqMap[k] > maxF) {
                        maxF = freqMap[k];
                        mode = k;
                    }
                }
                this.imputationRules[col] = mode;
                const uniqueCats = Object.keys(freqMap).sort();
                this.featureStats[col] = {
                    type: 'categorical',
                    mode: mode,
                    categories: uniqueCats
                };
            }
        }

        // 3. Impute missing values and prepare clean records
        const cleanedRows = [];
        for (let i = 0; i < workingData.length; i++) {
            const raw = workingData[i];
            const clean = {};

            // Target column
            let rawTarget = raw[targetCol];
            if (rawTarget === undefined || rawTarget === null || String(rawTarget).trim() === '') {
                continue; // Skip rows missing target
            }
            clean[targetCol] = String(rawTarget).trim();

            for (const col of selectedFeatures) {
                let v = raw[col];
                if (v === undefined || v === null || String(v).trim() === '') {
                    clean[col] = this.imputationRules[col];
                    this.cleaningStats.imputedCells++;
                } else {
                    if (this.columnTypes[col] === 'numeric') {
                        const num = Number(v);
                        if (isNaN(num) || !isFinite(num)) {
                            clean[col] = this.imputationRules[col];
                            this.cleaningStats.imputedCells++;
                        } else {
                            clean[col] = num;
                        }
                    } else {
                        clean[col] = String(v).trim();
                    }
                }
            }
            cleanedRows.push(clean);
        }

        // 4. Target Class Distribution and Encoding
        this.classCounts = {};
        for (let i = 0; i < cleanedRows.length; i++) {
            const t = cleanedRows[i][targetCol];
            this.classCounts[t] = (this.classCounts[t] || 0) + 1;
        }

        const distinctClasses = Object.keys(this.classCounts).sort();
        if (distinctClasses.length < 2) {
            throw new Error(`Target column "${targetCol}" contains only ${distinctClasses.length} distinct class (${distinctClasses.join(', ')}). Classification requires at least 2 classes.`);
        }

        const countsArray = Object.values(this.classCounts);
        const maxClassCount = Math.max(...countsArray);
        const minClassCount = Math.min(...countsArray);
        this.imbalanceRatio = minClassCount > 0 ? (maxClassCount / minClassCount) : 1;
        this.isImbalanced = this.imbalanceRatio >= 3.0;

        distinctClasses.forEach((cls) => {
            this.targetMap[cls] = cls;
            this.targetInverseMap[cls] = cls;
        });

        // 5. Feature Encoding (Categorical -> One-hot or Label)
        this.finalFeatureNames = [];
        const featureEncoders = [];

        for (const col of selectedFeatures) {
            if (this.columnTypes[col] === 'numeric') {
                this.finalFeatureNames.push(col);
                featureEncoders.push({
                    type: 'numeric',
                    col: col,
                    transform: (row) => [Number(row[col])]
                });
            } else {
                // Categorical
                this.cleaningStats.encodedColumns.push(col);
                const categories = this.featureStats[col].categories;
                if (encodingType === 'onehot') {
                    for (const cat of categories) {
                        this.finalFeatureNames.push(`${col}_${cat}`);
                    }
                    featureEncoders.push({
                        type: 'onehot',
                        col: col,
                        categories: categories,
                        transform: (row) => {
                            const val = String(row[col]);
                            return categories.map(cat => (cat === val ? 1 : 0));
                        }
                    });
                } else {
                    // Label encoding
                    this.finalFeatureNames.push(col);
                    const catMap = {};
                    categories.forEach((cat, idx) => { catMap[cat] = idx; });
                    featureEncoders.push({
                        type: 'label',
                        col: col,
                        catMap: catMap,
                        transform: (row) => {
                            const val = String(row[col]);
                            return [catMap[val] !== undefined ? catMap[val] : 0];
                        }
                    });
                }
            }
        }

        this.featureEncoders = featureEncoders;

        // 6. Build final numerical matrix X and label array y
        const X = [];
        const y = [];

        for (let i = 0; i < cleanedRows.length; i++) {
            const row = cleanedRows[i];
            const xRow = [];
            for (const enc of featureEncoders) {
                const vals = enc.transform(row);
                for (let k = 0; k < vals.length; k++) {
                    xRow.push(vals[k]);
                }
            }
            X.push(xRow);
            y.push(row[targetCol]);
        }

        return {
            X,
            y,
            finalFeatureNames: this.finalFeatureNames,
            classCounts: this.classCounts,
            distinctClasses,
            imbalanceRatio: this.imbalanceRatio,
            isImbalanced: this.isImbalanced,
            cleaningStats: this.cleaningStats,
            featureStats: this.featureStats
        };
    }

    // Stratified Train/Test split
    stratifiedSplit(X, y, testSize = 0.2, seed = 42) {
        const rng = new PreprocessPRNG(seed);
        const classIndices = {};
        for (let i = 0; i < y.length; i++) {
            const c = y[i];
            if (!classIndices[c]) classIndices[c] = [];
            classIndices[c].push(i);
        }

        const trainIndices = [];
        const testIndices = [];

        for (const c in classIndices) {
            const indices = classIndices[c].slice();
            // Shuffle indices using seeded PRNG
            for (let i = indices.length - 1; i > 0; i--) {
                const j = Math.floor(rng.next() * (i + 1));
                [indices[i], indices[j]] = [indices[j], indices[i]];
            }

            const nTest = Math.max(1, Math.round(indices.length * testSize));
            const testPart = indices.slice(0, nTest);
            const trainPart = indices.slice(nTest);

            testIndices.push(...testPart);
            trainIndices.push(...trainPart);
        }

        const X_train = trainIndices.map(i => X[i]);
        const y_train = trainIndices.map(i => y[i]);
        const X_test = testIndices.map(i => X[i]);
        const y_test = testIndices.map(i => y[i]);

        return { X_train, y_train, X_test, y_test, trainIndices, testIndices };
    }

    // Transform a single user-input object (for interactive prediction)
    transformSingleInput(rawInput) {
        const cleanRow = {};
        for (const col of this.featureColumns) {
            let v = rawInput[col];
            if (v === undefined || v === null || String(v).trim() === '') {
                cleanRow[col] = this.imputationRules[col];
            } else if (this.columnTypes[col] === 'numeric') {
                const num = Number(v);
                cleanRow[col] = (isNaN(num) || !isFinite(num)) ? this.imputationRules[col] : num;
            } else {
                cleanRow[col] = String(v).trim();
            }
        }

        const xRow = [];
        for (const enc of this.featureEncoders) {
            const vals = enc.transform(cleanRow);
            for (let k = 0; k < vals.length; k++) {
                xRow.push(vals[k]);
            }
        }
        return xRow;
    }
}

if (typeof module !== 'undefined' && module.exports) {
    module.exports = { DataPreprocessor };
} else if (typeof self !== 'undefined') {
    self.DataPreprocessor = DataPreprocessor;
}
