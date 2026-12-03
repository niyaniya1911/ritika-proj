/**
 * app.js - UI Controller, File Ingestion, Web Worker Orchestration, Prediction Form, and Exports
 */

document.addEventListener('DOMContentLoaded', () => {
    // State management
    const state = {
        rawFileName: '',
        rawHeaders: [],
        rawRows: [],
        preprocessor: new DataPreprocessor(),
        charts: new AppCharts(),
        processedData: null,
        splitData: null,
        trainedModel: null,
        evaluationResults: null,
        isTraining: false,
        worker: null
    };

    // DOM Elements
    const elements = {
        themeToggle: document.getElementById('theme-toggle'),
        dropZone: document.getElementById('drop-zone'),
        fileInput: document.getElementById('file-input'),
        btnLoadSampleAi4i: document.getElementById('btn-load-sample-ai4i'),
        btnLoadSampleIris: document.getElementById('btn-load-sample-iris'),
        fileSummaryBadge: document.getElementById('file-summary-badge'),
        previewSection: document.getElementById('preview-section'),
        previewTableHead: document.getElementById('preview-thead'),
        previewTableBody: document.getElementById('preview-tbody'),
        previewMeta: document.getElementById('preview-meta'),
        
        setupSection: document.getElementById('setup-section'),
        targetSelect: document.getElementById('target-select'),
        featuresContainer: document.getElementById('features-container'),
        btnSelectAllFeatures: document.getElementById('btn-select-all-features'),
        btnDeselectAllFeatures: document.getElementById('btn-deselect-all-features'),
        
        preprocessSection: document.getElementById('preprocess-section'),
        preprocessStatsGrid: document.getElementById('preprocess-stats-grid'),
        imbalanceAlert: document.getElementById('imbalance-alert'),
        imbalanceAlertText: document.getElementById('imbalance-alert-text'),
        encodingSelect: document.getElementById('encoding-select'),
        
        trainTestSlider: document.getElementById('train-test-slider'),
        trainTestValue: document.getElementById('train-test-value'),
        nTreesInput: document.getElementById('n-trees-input'),
        maxDepthInput: document.getElementById('max-depth-input'),
        minSamplesSplitInput: document.getElementById('min-samples-split-input'),
        maxFeaturesSelect: document.getElementById('max-features-select'),
        randomSeedInput: document.getElementById('random-seed-input'),
        balancedBootstrapCheckbox: document.getElementById('balanced-bootstrap-checkbox'),
        
        btnTrainModel: document.getElementById('btn-train-model'),
        btnAutoTune: document.getElementById('btn-auto-tune'),
        trainingProgressContainer: document.getElementById('training-progress-container'),
        progressBar: document.getElementById('progress-bar'),
        progressPercent: document.getElementById('progress-percent'),
        progressMessage: document.getElementById('progress-message'),
        
        resultsSection: document.getElementById('results-section'),
        metricAccuracy: document.getElementById('metric-accuracy'),
        metricBaseline: document.getElementById('metric-baseline'),
        metricF1: document.getElementById('metric-f1'),
        metricPrecision: document.getElementById('metric-precision'),
        metricRecall: document.getElementById('metric-recall'),
        metricOOB: document.getElementById('metric-oob'),
        imbalanceNoticeBox: document.getElementById('imbalance-notice-box'),
        imbalanceNoticeText: document.getElementById('imbalance-notice-text'),
        conclusionText: document.getElementById('conclusion-text'),
        topFeaturesHighlightText: document.getElementById('top-features-highlight-text'),
        perClassTableHead: document.getElementById('per-class-thead'),
        perClassTableBody: document.getElementById('per-class-tbody'),
        
        predictionSection: document.getElementById('prediction-section'),
        predictionForm: document.getElementById('prediction-form'),
        btnRunPrediction: document.getElementById('btn-run-prediction'),
        predictionResultCard: document.getElementById('prediction-result-card'),
        predictedClassBadge: document.getElementById('predicted-class-badge'),
        predictionConfidence: document.getElementById('prediction-confidence'),
        predictionExplanationText: document.getElementById('prediction-explanation-text'),
        
        exportSection: document.getElementById('export-section'),
        btnExportMetricsCsv: document.getElementById('btn-export-metrics-csv'),
        btnExportMetricsJson: document.getElementById('btn-export-metrics-json'),
        btnExportModelJson: document.getElementById('btn-export-model-json')
    };

    // Initialize Theme
    const initTheme = () => {
        const savedTheme = localStorage.getItem('rf_theme') || (window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
        document.documentElement.setAttribute('data-theme', savedTheme);
        elements.themeToggle.textContent = savedTheme === 'dark' ? '☀️ Light Mode' : '🌙 Dark Mode';
    };

    elements.themeToggle.addEventListener('click', () => {
        const currentTheme = document.documentElement.getAttribute('data-theme');
        const newTheme = currentTheme === 'dark' ? 'light' : 'dark';
        document.documentElement.setAttribute('data-theme', newTheme);
        localStorage.setItem('rf_theme', newTheme);
        elements.themeToggle.textContent = newTheme === 'dark' ? '☀️ Light Mode' : '🌙 Dark Mode';
        // Redraw active charts to adapt colors
        if (state.evaluationResults) {
            renderEvaluationViews(state.evaluationResults);
        }
        if (state.processedData) {
            state.charts.renderClassDistribution('canvas-class-dist', state.processedData.classCounts, state.processedData.isImbalanced);
        }
    });

    initTheme();

    // Train/Test Slider update
    elements.trainTestSlider.addEventListener('input', (e) => {
        const trainPct = parseInt(e.target.value, 10);
        const testPct = 100 - trainPct;
        elements.trainTestValue.textContent = `${trainPct}% Train / ${testPct}% Test`;
    });

    // File Upload handling
    elements.dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        elements.dropZone.classList.add('drag-over');
    });

    elements.dropZone.addEventListener('dragleave', () => {
        elements.dropZone.classList.remove('drag-over');
    });

    elements.dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        elements.dropZone.classList.remove('drag-over');
        if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
            handleFileUpload(e.dataTransfer.files[0]);
        }
    });

    elements.fileInput.addEventListener('change', (e) => {
        if (e.target.files && e.target.files.length > 0) {
            handleFileUpload(e.target.files[0]);
        }
    });

    // Sample Dataset Loaders
    elements.btnLoadSampleAi4i.addEventListener('click', () => {
        loadCsvFromPath('sample/ai4i2020.csv', 'ai4i2020.csv');
    });

    elements.btnLoadSampleIris.addEventListener('click', () => {
        loadCsvFromPath('sample/iris.csv', 'iris.csv');
    });

    function loadCsvFromPath(url, displayName) {
        setLoadingState(true, `Loading ${displayName}...`);
        fetch(url)
            .then(res => {
                if (!res.ok) throw new Error(`HTTP ${res.status}: Failed to read ${url}`);
                return res.text();
            })
            .then(csvText => {
                setLoadingState(false);
                parseCsvText(csvText, displayName);
            })
            .catch(err => {
                setLoadingState(false);
                console.warn('Fetch failed (likely file:// protocol CORS):', err);
                alert(`Could not fetch "${url}" directly via browser HTTP request (browser security restricts relative fetch() when opened via file://).\n\nPlease click "Browse CSV" and select the file from the "sample" folder, or run a local static server (e.g. npx serve or python -m http.server).`);
            });
    }

    function handleFileUpload(file) {
        if (!file.name.toLowerCase().endsWith('.csv')) {
            alert('Please select a valid .csv file.');
            return;
        }
        setLoadingState(true, `Parsing ${file.name}...`);
        Papa.parse(file, {
            header: true,
            dynamicTyping: false,
            skipEmptyLines: 'greedy',
            complete: (results) => {
                setLoadingState(false);
                if (results.errors && results.errors.length > 0) {
                    console.warn('PapaParse warnings:', results.errors);
                }
                processParsedDataset(results.meta.fields, results.data, file.name);
            },
            error: (err) => {
                setLoadingState(false);
                alert(`Error reading CSV: ${err.message}`);
            }
        });
    }

    function parseCsvText(csvText, fileName) {
        Papa.parse(csvText, {
            header: true,
            dynamicTyping: false,
            skipEmptyLines: 'greedy',
            complete: (results) => {
                processParsedDataset(results.meta.fields, results.data, fileName);
            },
            error: (err) => {
                alert(`Error parsing CSV: ${err.message}`);
            }
        });
    }

    function processParsedDataset(headers, rows, fileName) {
        if (!rows || rows.length < 5) {
            alert('The dataset contains fewer than 5 rows. Please upload a non-empty tabular dataset.');
            return;
        }

        // Clean headers: trim whitespace
        const cleanHeaders = headers.map(h => (h || '').trim()).filter(h => h.length > 0);
        state.rawFileName = fileName;
        state.rawHeaders = cleanHeaders;
        state.rawRows = rows;

        // Reset downstream sections
        elements.resultsSection.classList.add('hidden');
        elements.predictionSection.classList.add('hidden');
        elements.exportSection.classList.add('hidden');

        // Update file badge
        elements.fileSummaryBadge.textContent = `${fileName} — ${rows.length.toLocaleString()} rows × ${cleanHeaders.length} columns`;
        elements.fileSummaryBadge.classList.remove('hidden');

        // Render preview table
        renderPreviewTable(cleanHeaders, rows);

        // Analyze column types and detect ID-like columns
        const colTypes = state.preprocessor.analyzeColumns(cleanHeaders, rows);

        // Populate Target Dropdown & Feature Checkboxes
        setupDataConfigUI(cleanHeaders, colTypes);

        // Automatically trigger initial preprocessing view
        executePreprocessing();
    }

    function renderPreviewTable(headers, rows) {
        elements.previewSection.classList.remove('hidden');
        elements.previewMeta.textContent = `Showing first ${Math.min(10, rows.length)} rows of ${rows.length.toLocaleString()} total rows`;

        // Thead
        elements.previewTableHead.innerHTML = `<tr>${headers.map(h => `<th>${escapeHtml(h)}</th>`).join('')}</tr>`;

        // Tbody
        const previewRows = rows.slice(0, 10);
        elements.previewTableBody.innerHTML = previewRows.map(row => `
            <tr>${headers.map(h => `<td>${escapeHtml(row[h] !== undefined ? String(row[h]) : '')}</td>`).join('')}</tr>
        `).join('');
    }

    function setupDataConfigUI(headers, colTypes) {
        elements.setupSection.classList.remove('hidden');

        // Populate Target Dropdown
        elements.targetSelect.innerHTML = '';
        let defaultTarget = headers[headers.length - 1]; // Default to last column

        // Smart guess: if column contains "failure", "target", "label", "class", "species", pick it
        for (const h of headers) {
            if (/failure|target|label|class|species|churn|outcome|status/i.test(h)) {
                defaultTarget = h;
                break;
            }
        }

        headers.forEach(h => {
            const opt = document.createElement('option');
            opt.value = h;
            opt.textContent = `${h} (${colTypes[h]})`;
            if (h === defaultTarget) opt.selected = true;
            elements.targetSelect.appendChild(opt);
        });

        // Populate Features Checkboxes
        renderFeatureCheckboxes(defaultTarget);

        // Target change listener
        elements.targetSelect.onchange = () => {
            renderFeatureCheckboxes(elements.targetSelect.value);
            executePreprocessing();
        };

        // Select All / Deselect All
        elements.btnSelectAllFeatures.onclick = () => {
            document.querySelectorAll('.feature-checkbox').forEach(cb => { cb.checked = true; });
            executePreprocessing();
        };

        elements.btnDeselectAllFeatures.onclick = () => {
            document.querySelectorAll('.feature-checkbox').forEach(cb => { cb.checked = false; });
            executePreprocessing();
        };
    }

    function renderFeatureCheckboxes(targetCol) {
        elements.featuresContainer.innerHTML = '';
        const colTypes = state.preprocessor.columnTypes;

        state.rawHeaders.forEach(col => {
            if (col === targetCol) return; // Do not include target as feature

            const type = colTypes[col];
            const isIdLike = (type === 'id');
            // Auto-detect known leakage columns in AI4I dataset (TWF, HDF, PWF, OSF, RNF)
            const isAi4iLeakage = /^(twf|hdf|pwf|osf|rnf|product id|udi)$/i.test(col.trim());
            const autoChecked = !isIdLike && !isAi4iLeakage;

            const badgeClass = type === 'numeric' ? 'badge-numeric' : (type === 'categorical' ? 'badge-cat' : 'badge-id');
            const noteText = isAi4iLeakage ? ' (Leakage / ID Auto-Excluded)' : (isIdLike ? ' (ID Auto-Excluded)' : '');

            const card = document.createElement('label');
            card.className = `feature-card ${autoChecked ? 'checked' : 'excluded'}`;
            card.innerHTML = `
                <input type="checkbox" class="feature-checkbox" value="${escapeHtml(col)}" ${autoChecked ? 'checked' : ''}>
                <span class="feature-title">${escapeHtml(col)}</span>
                <span class="feature-badge ${badgeClass}">${type}</span>
                <span class="feature-subtext">${noteText}</span>
            `;

            const checkbox = card.querySelector('input');
            checkbox.addEventListener('change', () => {
                if (checkbox.checked) {
                    card.classList.remove('excluded');
                    card.classList.add('checked');
                } else {
                    card.classList.remove('checked');
                    card.classList.add('excluded');
                }
                executePreprocessing();
            });

            elements.featuresContainer.appendChild(card);
        });
    }

    function getSelectedFeatures() {
        const checkboxes = document.querySelectorAll('.feature-checkbox:checked');
        return Array.from(checkboxes).map(cb => cb.value);
    }

    // Trigger data cleaning and preprocessing pipeline
    function executePreprocessing() {
        const targetCol = elements.targetSelect.value;
        const selectedFeatures = getSelectedFeatures();

        if (!targetCol) return;
        if (selectedFeatures.length === 0) {
            elements.preprocessSection.classList.add('hidden');
            return;
        }

        try {
            const encodingType = elements.encodingSelect ? elements.encodingSelect.value : 'onehot';
            state.processedData = state.preprocessor.process(
                state.rawRows,
                targetCol,
                selectedFeatures,
                encodingType
            );

            elements.preprocessSection.classList.remove('hidden');

            // Render stats grid
            const stats = state.processedData.cleaningStats;
            elements.preprocessStatsGrid.innerHTML = `
                <div class="stat-card">
                    <span class="stat-label">Cleaned Rows</span>
                    <span class="stat-value">${state.processedData.X.length.toLocaleString()}</span>
                </div>
                <div class="stat-card">
                    <span class="stat-label">Features Encoded</span>
                    <span class="stat-value">${state.processedData.finalFeatureNames.length}</span>
                </div>
                <div class="stat-card">
                    <span class="stat-label">Duplicates Dropped</span>
                    <span class="stat-value">${stats.duplicatesRemoved.toLocaleString()}</span>
                </div>
                <div class="stat-card">
                    <span class="stat-label">Missing Cells Imputed</span>
                    <span class="stat-value">${stats.imputedCells.toLocaleString()}</span>
                </div>
            `;

            // Imbalance Alert
            if (state.processedData.isImbalanced) {
                elements.imbalanceAlert.classList.remove('hidden');
                elements.imbalanceAlertText.textContent = `Severe class imbalance detected (Ratio ${state.processedData.imbalanceRatio.toFixed(1)}:1). Consider enabling 'Class-balanced bootstrap' if prioritizing minority recall.`;
                elements.balancedBootstrapCheckbox.checked = false;
            } else {
                elements.imbalanceAlert.classList.add('hidden');
                elements.balancedBootstrapCheckbox.checked = false;
            }

            // Render Class Distribution Chart
            state.charts.renderClassDistribution('canvas-class-dist', state.processedData.classCounts, state.processedData.isImbalanced);

        } catch (err) {
            console.error('Preprocessing error:', err);
            alert(`Preprocessing error: ${err.message}`);
        }
    }

    if (elements.encodingSelect) {
        elements.encodingSelect.addEventListener('change', () => {
            executePreprocessing();
        });
    }

    // Train Model Button
    elements.btnTrainModel.addEventListener('click', () => {
        startTraining(false);
    });

    // Auto-Tune Button
    elements.btnAutoTune.addEventListener('click', () => {
        startTraining(true);
    });

    // Worker Initialization with robust fallback
    function getTrainingWorker() {
        if (state.worker) return state.worker;

        try {
            // Attempt standard worker script
            state.worker = new Worker('js/worker.js');
            return state.worker;
        } catch (err) {
            console.warn('Standard Web Worker initialization failed (file:// CORS constraint likely). Using Blob Worker fallback.', err);
            // Fallback: create worker via blob if worker.js cannot be fetched directly
            return null;
        }
    }

    function startTraining(isAutoTune = false) {
        if (state.isTraining) return;
        if (!state.processedData || state.processedData.X.length < 5) {
            alert('Please select valid features and target with sufficient data before training.');
            return;
        }

        const selectedFeatures = getSelectedFeatures();
        if (selectedFeatures.length === 0) {
            alert('Please select at least one feature column to train.');
            return;
        }

        const trainPct = parseInt(elements.trainTestSlider.value, 10);
        const testSize = (100 - trainPct) / 100;
        const seed = parseInt(elements.randomSeedInput.value, 10) || 42;

        // Perform Stratified Train/Test Split
        state.splitData = state.preprocessor.stratifiedSplit(
            state.processedData.X,
            state.processedData.y,
            testSize,
            seed
        );

        const hyperparams = {
            nEstimators: parseInt(elements.nTreesInput.value, 10) || 40,
            maxDepth: elements.maxDepthInput.value ? parseInt(elements.maxDepthInput.value, 10) : 12,
            minSamplesSplit: parseInt(elements.minSamplesSplitInput.value, 10) || 2,
            maxFeatures: elements.maxFeaturesSelect.value,
            balancedBootstrap: elements.balancedBootstrapCheckbox.checked,
            randomSeed: seed
        };

        const payload = {
            X_train: state.splitData.X_train,
            y_train: state.splitData.y_train,
            X_test: state.splitData.X_test,
            y_test: state.splitData.y_test,
            featureNames: state.processedData.finalFeatureNames,
            classes: state.processedData.distinctClasses,
            hyperparams: hyperparams,
            datasetInfo: {
                isImbalanced: state.processedData.isImbalanced,
                imbalanceRatio: state.processedData.imbalanceRatio,
                initialRowCount: state.processedData.cleaningStats.initialRowCount
            },
            balancedBootstrapDefault: elements.balancedBootstrapCheckbox.checked
        };

        state.isTraining = true;
        showTrainingProgress(true);
        updateProgress(5, isAutoTune ? 'Initiating Auto-Tune parameter search...' : 'Preparing bootstrap training partitions...');

        // Try Web Worker execution first
        let workerInstance = null;
        try {
            workerInstance = new Worker('js/worker.js');
        } catch (e) {
            console.warn('Web Worker creation failed:', e);
        }

        if (workerInstance) {
            workerInstance.onmessage = (e) => {
                const msg = e.data;
                if (msg.type === 'progress') {
                    updateProgress(msg.percent, msg.message);
                } else if (msg.type === 'success') {
                    handleTrainingSuccess(msg.result);
                    workerInstance.terminate();
                } else if (msg.type === 'error') {
                    alert(`Training error: ${msg.error}`);
                    finishTraining();
                    workerInstance.terminate();
                }
            };

            workerInstance.onerror = (err) => {
                console.error('Worker runtime error. Falling back to in-thread async training.', err);
                workerInstance.terminate();
                runInThreadTraining(payload, isAutoTune);
            };

            workerInstance.postMessage({
                action: isAutoTune ? 'autotune' : 'train',
                payload: payload
            });
        } else {
            // In-thread asynchronous training fallback with chunked UI ticks
            runInThreadTraining(payload, isAutoTune);
        }
    }

    // In-thread fallback if browser security strictly blocks external worker
    function runInThreadTraining(payload, isAutoTune) {
        setTimeout(() => {
            try {
                updateProgress(20, 'Training Random Forest ensemble...');
                const rf = new RandomForestClassifier({
                    nEstimators: parseInt(payload.hyperparams.nEstimators, 10),
                    maxDepth: payload.hyperparams.maxDepth,
                    minSamplesSplit: parseInt(payload.hyperparams.minSamplesSplit, 10),
                    maxFeatures: payload.hyperparams.maxFeatures,
                    balancedBootstrap: payload.hyperparams.balancedBootstrap,
                    randomSeed: payload.hyperparams.randomSeed
                });

                rf.fit(payload.X_train, payload.y_train, payload.featureNames, (p) => {
                    updateProgress(Math.min(90, 20 + Math.floor(p * 0.7)), `Constructing trees (${p}%)...`);
                });

                const { predictions, probabilities } = rf.predictBatch(payload.X_test);
                const cumulativeCurve = rf.evaluateCumulativeAccuracy(payload.X_test, payload.y_test);
                const initialEval = ModelEvaluator.evaluate(
                    payload.y_test,
                    predictions,
                    probabilities,
                    payload.classes,
                    rf.oobScore,
                    rf.featureImportances,
                    payload.datasetInfo
                );
                const permImportance = rf.computePermutationImportance(payload.X_test, payload.y_test, initialEval.accuracy);
                const finalEval = ModelEvaluator.evaluate(
                    payload.y_test,
                    predictions,
                    probabilities,
                    payload.classes,
                    rf.oobScore,
                    permImportance,
                    payload.datasetInfo
                );

                handleTrainingSuccess({
                    metrics: finalEval,
                    cumulativeCurve,
                    impurityImportance: rf.featureImportances,
                    permutationImportance: permImportance,
                    serializedModel: rf.toJSON(),
                    classes: rf.classes,
                    featureNames: rf.featureNames
                });
            } catch (err) {
                console.error('In-thread training error:', err);
                alert(`Training failed: ${err.message}`);
                finishTraining();
            }
        }, 50);
    }

    function showTrainingProgress(show) {
        if (show) {
            elements.trainingProgressContainer.classList.remove('hidden');
            elements.btnTrainModel.disabled = true;
            elements.btnAutoTune.disabled = true;
        } else {
            elements.trainingProgressContainer.classList.add('hidden');
            elements.btnTrainModel.disabled = false;
            elements.btnAutoTune.disabled = false;
        }
    }

    function updateProgress(percent, message) {
        elements.progressBar.style.width = `${percent}%`;
        elements.progressPercent.textContent = `${percent}%`;
        elements.progressMessage.textContent = message;
    }

    function finishTraining() {
        state.isTraining = false;
        showTrainingProgress(false);
    }

    function handleTrainingSuccess(result) {
        finishTraining();
        state.evaluationResults = result;
        state.trainedModel = result.serializedModel;

        // Render all Live Results
        renderEvaluationViews(result);

        // Build Dynamic Prediction Form
        buildDynamicPredictionForm();

        // Reveal sections
        elements.resultsSection.classList.remove('hidden');
        elements.predictionSection.classList.remove('hidden');
        elements.exportSection.classList.remove('hidden');

        // Scroll to results
        elements.resultsSection.scrollIntoView({ behavior: 'smooth' });
    }

    function renderEvaluationViews(result) {
        const m = result.metrics;

        // Metric Score Badges
        elements.metricAccuracy.textContent = `${(m.accuracy * 100).toFixed(1)}%`;
        elements.metricBaseline.textContent = `${(m.baselineAccuracy * 100).toFixed(1)}%`;
        elements.metricF1.textContent = `${(m.macroF1 * 100).toFixed(1)}%`;
        elements.metricPrecision.textContent = `${(m.macroPrecision * 100).toFixed(1)}%`;
        elements.metricRecall.textContent = `${(m.macroRecall * 100).toFixed(1)}%`;
        elements.metricOOB.textContent = m.oobScore !== null ? `${(m.oobScore * 100).toFixed(1)}%` : 'N/A';

        // Imbalance Notice Box
        if (m.hasImbalanceWarning) {
            elements.imbalanceNoticeBox.classList.remove('hidden');
            elements.imbalanceNoticeText.textContent = `Warning: High test accuracy (${(m.accuracy * 100).toFixed(1)}%) alongside lower Macro-F1 (${(m.macroF1 * 100).toFixed(1)}%) reflects severe class imbalance. Rely primarily on Recall and F1 score for the minority class rather than raw accuracy.`;
        } else {
            elements.imbalanceNoticeBox.classList.add('hidden');
        }

        // Auto-Generated Conclusion
        elements.conclusionText.textContent = m.conclusionText;

        // Top Contributing Features Highlight
        const topFeatures = (result.permutationImportance && result.permutationImportance.length > 0)
            ? result.permutationImportance
            : result.impurityImportance;

        if (topFeatures && topFeatures.length >= 2) {
            const f1 = topFeatures[0];
            const f2 = topFeatures[1];
            const combinedPct = ((f1.importance + f2.importance) * 100).toFixed(1);
            elements.topFeaturesHighlightText.innerHTML = `
                Key Drivers: <strong>${escapeHtml(f1.feature)}</strong> (${(f1.importance * 100).toFixed(1)}%) and <strong>${escapeHtml(f2.feature)}</strong> (${(f2.importance * 100).toFixed(1)}%) together account for <strong>${combinedPct}%</strong> of total predictive importance across the test ensemble.
            `;
        } else if (topFeatures && topFeatures.length === 1) {
            elements.topFeaturesHighlightText.innerHTML = `
                Key Driver: <strong>${escapeHtml(topFeatures[0].feature)}</strong> (${(topFeatures[0].importance * 100).toFixed(1)}%) dominates the ensemble splits.
            `;
        }

        // Confusion Matrix Heatmap
        state.charts.renderConfusionMatrix('cm-container', m.confusionMatrix);

        // ROC Curve
        state.charts.renderROCCurve('canvas-roc-curve', m.rocData);

        // Feature Importance Chart (Impurity vs Permutation)
        state.charts.renderFeatureImportance('canvas-feature-importance', result.impurityImportance, result.permutationImportance);

        // Cumulative Accuracy vs Trees
        state.charts.renderTreesVsAccuracy('canvas-trees-accuracy', result.cumulativeCurve, m.baselineAccuracy);

        // Per-class Metrics Table
        renderPerClassTable(m.perClass);
    }

    function renderPerClassTable(perClass) {
        elements.perClassTableHead.innerHTML = `
            <tr>
                <th>Class Label</th>
                <th>Precision</th>
                <th>Recall</th>
                <th>F1-Score</th>
                <th>Test Support (Samples)</th>
            </tr>
        `;

        elements.perClassTableBody.innerHTML = Object.keys(perClass).map(c => {
            const item = perClass[c];
            return `
                <tr>
                    <td class="class-name-cell"><strong>${escapeHtml(c)}</strong></td>
                    <td>${(item.precision * 100).toFixed(1)}%</td>
                    <td>${(item.recall * 100).toFixed(1)}%</td>
                    <td>${(item.f1 * 100).toFixed(1)}%</td>
                    <td>${item.support.toLocaleString()}</td>
                </tr>
            `;
        }).join('');
    }

    // Build Dynamic Prediction Form
    function buildDynamicPredictionForm() {
        const container = elements.predictionForm;
        container.innerHTML = '';
        const featureStats = state.preprocessor.featureStats;
        const selectedFeatures = state.preprocessor.featureColumns;

        selectedFeatures.forEach(col => {
            const stats = featureStats[col];
            const group = document.createElement('div');
            group.className = 'form-group';

            if (stats.type === 'numeric') {
                group.innerHTML = `
                    <label class="form-label">${escapeHtml(col)} <span class="range-subtext">[${stats.min.toFixed(1)} – ${stats.max.toFixed(1)}]</span></label>
                    <input type="number" class="form-control pred-input" data-col="${escapeHtml(col)}" data-type="numeric"
                           min="${stats.min}" max="${stats.max}" step="${stats.step}" value="${stats.median}" required>
                `;
            } else {
                const optionsHtml = stats.categories.map(cat => `
                    <option value="${escapeHtml(cat)}" ${cat === stats.mode ? 'selected' : ''}>${escapeHtml(cat)}</option>
                `).join('');
                group.innerHTML = `
                    <label class="form-label">${escapeHtml(col)}</label>
                    <select class="form-control pred-input" data-col="${escapeHtml(col)}" data-type="categorical">
                        ${optionsHtml}
                    </select>
                `;
            }
            container.appendChild(group);
        });
    }

    // Execute Live Interactive Prediction
    elements.btnRunPrediction.addEventListener('click', () => {
        if (!state.trainedModel) {
            alert('Please train a model before making predictions.');
            return;
        }

        const inputs = document.querySelectorAll('.pred-input');
        const rawValues = {};
        for (const input of inputs) {
            const col = input.getAttribute('data-col');
            rawValues[col] = input.value;
        }

        // Transform single input through preprocessing pipeline
        const xRow = state.preprocessor.transformSingleInput(rawValues);

        // Reconstruct prediction using serialized model trees or active classifier
        const probabilities = predictWithSerializedModel(state.trainedModel, xRow);
        
        let bestClass = state.trainedModel.classes[0];
        let maxP = -1;
        for (const c in probabilities) {
            if (probabilities[c] > maxP) {
                maxP = probabilities[c];
                bestClass = c;
            }
        }

        // Display results
        elements.predictionResultCard.classList.remove('hidden');
        elements.predictedClassBadge.textContent = `Predicted Class: ${bestClass}`;
        elements.predictionConfidence.textContent = `Confidence: ${(maxP * 100).toFixed(1)}%`;

        // Render probabilities bar chart
        state.charts.renderPredictionProbabilities('canvas-prediction-probs', probabilities, bestClass);

        // Feature pushing narrative
        const topDriver = (state.evaluationResults.permutationImportance && state.evaluationResults.permutationImportance.length > 0)
            ? state.evaluationResults.permutationImportance[0].feature
            : state.evaluationResults.impurityImportance[0].feature;

        elements.predictionExplanationText.innerHTML = `
            Prediction determined by aggregate vote across <strong>${state.trainedModel.nEstimators}</strong> CART decision trees. Primary decision thresholds were influenced heavily by <strong>${escapeHtml(topDriver)}</strong>.
        `;
    });

    function predictWithSerializedModel(model, x) {
        const classVotes = {};
        model.classes.forEach(c => { classVotes[c] = 0; });

        for (const root of model.trees) {
            const leaf = traverseSerializedTree(root, x);
            for (const c in leaf.probabilities) {
                classVotes[c] = (classVotes[c] || 0) + leaf.probabilities[c];
            }
        }

        const totalTrees = model.trees.length;
        const probs = {};
        model.classes.forEach(c => {
            probs[c] = classVotes[c] / totalTrees;
        });
        return probs;
    }

    function traverseSerializedTree(node, x) {
        if (node.isLeaf) return node;
        if (x[node.featureIndex] <= node.threshold) {
            return traverseSerializedTree(node.left, x);
        } else {
            return traverseSerializedTree(node.right, x);
        }
    }

    // Export Center
    elements.btnExportMetricsCsv.addEventListener('click', () => {
        if (!state.evaluationResults) return;
        const m = state.evaluationResults.metrics;
        let csvContent = "data:text/csv;charset=utf-8,";
        csvContent += "Metric,Value\n";
        csvContent += `Overall Accuracy,${(m.accuracy * 100).toFixed(2)}%\n`;
        csvContent += `Baseline Majority Accuracy,${(m.baselineAccuracy * 100).toFixed(2)}%\n`;
        csvContent += `Macro F1-Score,${(m.macroF1 * 100).toFixed(2)}%\n`;
        csvContent += `Macro Precision,${(m.macroPrecision * 100).toFixed(2)}%\n`;
        csvContent += `Macro Recall,${(m.macroRecall * 100).toFixed(2)}%\n`;
        csvContent += `OOB Score,${m.oobScore !== null ? (m.oobScore * 100).toFixed(2) + '%' : 'N/A'}\n\n`;

        csvContent += "Class,Precision,Recall,F1,Support\n";
        for (const c in m.perClass) {
            const row = m.perClass[c];
            csvContent += `${c},${(row.precision * 100).toFixed(2)}%,${(row.recall * 100).toFixed(2)}%,${(row.f1 * 100).toFixed(2)}%,${row.support}\n`;
        }

        csvContent += "\nFeature,Gini Impurity Importance (%),Permutation Importance (%)\n";
        const impMap = {};
        state.evaluationResults.impurityImportance.forEach(i => { impMap[i.feature] = (i.importance * 100).toFixed(2); });
        state.evaluationResults.permutationImportance.forEach(p => {
            csvContent += `"${p.feature}",${impMap[p.feature] || 0}%,${(p.importance * 100).toFixed(2)}%\n`;
        });

        downloadFile(encodeURI(csvContent), `rf_evaluation_metrics_${Date.now()}.csv`);
    });

    elements.btnExportMetricsJson.addEventListener('click', () => {
        if (!state.evaluationResults) return;
        const dataStr = "data:text/json;charset=utf-8," + encodeURIComponent(JSON.stringify(state.evaluationResults, null, 2));
        downloadFile(dataStr, `rf_metrics_${Date.now()}.json`);
    });

    elements.btnExportModelJson.addEventListener('click', () => {
        if (!state.trainedModel) return;
        const dataStr = "data:text/json;charset=utf-8," + encodeURIComponent(JSON.stringify(state.trainedModel, null, 2));
        downloadFile(dataStr, `random_forest_model_${Date.now()}.json`);
    });

    function downloadFile(uri, fileName) {
        const link = document.createElement('a');
        link.setAttribute('href', uri);
        link.setAttribute('download', fileName);
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
    }

    function setLoadingState(isLoading, message = '') {
        const statusEl = document.getElementById('loading-status');
        if (statusEl) {
            if (isLoading) {
                statusEl.classList.remove('hidden');
                statusEl.textContent = message;
            } else {
                statusEl.classList.add('hidden');
            }
        }
    }

    function escapeHtml(str) {
        if (str === null || str === undefined) return '';
        return String(str)
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#039;');
    }
});
