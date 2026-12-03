/**
 * charts.js - Chart.js Visualizations: Confusion Matrix, ROC-AUC, Feature Importance, Trees vs Accuracy
 */

class AppCharts {
    constructor() {
        this.instances = {};
    }

    // Safely destroy existing chart instance if present
    destroyChart(id) {
        if (this.instances[id]) {
            try {
                this.instances[id].destroy();
            } catch (e) {
                console.warn(`Error destroying chart ${id}:`, e);
            }
            delete this.instances[id];
        }
    }

    // Helper: detect dark mode
    isDark() {
        return document.documentElement.getAttribute('data-theme') === 'dark' ||
               (!document.documentElement.getAttribute('data-theme') && window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches);
    }

    getColors() {
        const dark = this.isDark();
        return {
            textColor: dark ? '#cbd5e1' : '#334155',
            gridColor: dark ? 'rgba(255, 255, 255, 0.08)' : 'rgba(0, 0, 0, 0.06)',
            primary: '#3b82f6',
            primaryLight: 'rgba(59, 130, 246, 0.4)',
            secondary: '#10b981',
            secondaryLight: 'rgba(16, 185, 129, 0.4)',
            accent: '#f59e0b',
            accentLight: 'rgba(245, 158, 11, 0.4)',
            danger: '#ef4444',
            dangerLight: 'rgba(239, 68, 68, 0.4)'
        };
    }

    // 1. Class Distribution Bar Chart
    renderClassDistribution(canvasId, classCounts, isImbalanced) {
        this.destroyChart(canvasId);
        const canvas = document.getElementById(canvasId);
        if (!canvas) return;

        const ctx = canvas.getContext('2d');
        const labels = Object.keys(classCounts);
        const counts = Object.values(classCounts);
        const total = counts.reduce((a, b) => a + b, 0);
        const colors = this.getColors();

        const backgroundColors = labels.map((_, i) => {
            if (isImbalanced && i === 1) return colors.dangerLight;
            return i % 2 === 0 ? 'rgba(59, 130, 246, 0.75)' : 'rgba(16, 185, 129, 0.75)';
        });

        const borderColors = labels.map((_, i) => {
            if (isImbalanced && i === 1) return colors.danger;
            return i % 2 === 0 ? '#3b82f6' : '#10b981';
        });

        this.instances[canvasId] = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels.map(l => `Class: ${l}`),
                datasets: [{
                    label: 'Sample Count',
                    data: counts,
                    backgroundColor: backgroundColors,
                    borderColor: borderColors,
                    borderWidth: 2,
                    borderRadius: 6
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        callbacks: {
                            afterLabel: (context) => {
                                const pct = ((context.raw / total) * 100).toFixed(1);
                                return `Share: ${pct}% of total (${context.raw} rows)`;
                            }
                        }
                    }
                },
                scales: {
                    y: {
                        beginAtZero: true,
                        ticks: { color: colors.textColor },
                        grid: { color: colors.gridColor }
                    },
                    x: {
                        ticks: { color: colors.textColor },
                        grid: { display: false }
                    }
                }
            }
        });
    }

    // 2. Render Confusion Matrix Heatmap as interactive HTML table with color gradients
    renderConfusionMatrix(containerId, cmData) {
        const container = document.getElementById(containerId);
        if (!container) return;

        const { classes, matrix } = cmData;
        const K = classes.length;
        let maxVal = 0;
        let totalVal = 0;

        for (let i = 0; i < K; i++) {
            for (let j = 0; j < K; j++) {
                if (matrix[i][j] > maxVal) maxVal = matrix[i][j];
                totalVal += matrix[i][j];
            }
        }

        let html = `
            <div class="cm-table-wrapper">
                <div class="cm-header-label">Predicted Class &rarr;</div>
                <table class="cm-table">
                    <thead>
                        <tr>
                            <th class="cm-axis-header">Actual &darr;</th>
                            ${classes.map(c => `<th>${c}</th>`).join('')}
                        </tr>
                    </thead>
                    <tbody>
        `;

        for (let i = 0; i < K; i++) {
            html += `<tr><th class="cm-row-header">${classes[i]}</th>`;
            for (let j = 0; j < K; j++) {
                const val = matrix[i][j];
                const pct = totalVal > 0 ? ((val / totalVal) * 100).toFixed(1) : '0';
                const intensity = maxVal > 0 ? (val / maxVal) : 0;
                const isDiag = i === j;

                // Color interpolation: blue/green for diagonal, orange/red for off-diagonal
                let bg;
                if (isDiag) {
                    bg = `rgba(16, 185, 129, ${Math.max(0.12, intensity * 0.85)})`;
                } else {
                    bg = val > 0 ? `rgba(239, 68, 68, ${Math.max(0.1, intensity * 0.75)})` : 'transparent';
                }

                html += `
                    <td class="cm-cell ${isDiag ? 'cm-diag' : 'cm-off'}" style="background-color: ${bg};" title="Actual: ${classes[i]}, Predicted: ${classes[j]} (${val} samples, ${pct}%)">
                        <span class="cm-count">${val.toLocaleString()}</span>
                        <span class="cm-pct">${pct}%</span>
                    </td>
                `;
            }
            html += `</tr>`;
        }

        html += `
                    </tbody>
                </table>
            </div>
        `;

        container.innerHTML = html;
    }

    // 3. ROC Curve Chart
    renderROCCurve(canvasId, rocData) {
        this.destroyChart(canvasId);
        const canvas = document.getElementById(canvasId);
        if (!canvas) return;

        const ctx = canvas.getContext('2d');
        const colors = this.getColors();

        if (!rocData || !rocData.points || rocData.points.length === 0) {
            canvas.parentElement.innerHTML = `<div class="info-notice">ROC Curve is tailored for binary targets. Multi-class per-class metrics are shown below.</div>`;
            return;
        }

        const dataPoints = rocData.points.map(p => ({ x: Number(p.x.toFixed(4)), y: Number(p.y.toFixed(4)) }));

        this.instances[canvasId] = new Chart(ctx, {
            type: 'line',
            data: {
                datasets: [
                    {
                        label: `ROC Curve (AUC = ${rocData.auc.toFixed(3)})`,
                        data: dataPoints,
                        borderColor: '#3b82f6',
                        backgroundColor: 'rgba(59, 130, 246, 0.15)',
                        fill: true,
                        tension: 0.1,
                        pointRadius: dataPoints.length > 50 ? 0 : 2,
                        pointHoverRadius: 5,
                        borderWidth: 2.5
                    },
                    {
                        label: 'Random Guess (AUC = 0.500)',
                        data: [{ x: 0, y: 0 }, { x: 1, y: 1 }],
                        borderColor: 'rgba(156, 163, 175, 0.6)',
                        borderDash: [5, 5],
                        borderWidth: 1.5,
                        pointRadius: 0,
                        fill: false
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        position: 'top',
                        labels: { color: colors.textColor }
                    },
                    tooltip: {
                        callbacks: {
                            label: (context) => `TPR: ${context.parsed.y.toFixed(3)}, FPR: ${context.parsed.x.toFixed(3)}`
                        }
                    }
                },
                scales: {
                    x: {
                        type: 'linear',
                        min: 0,
                        max: 1,
                        title: { display: true, text: 'False Positive Rate (1 - Specificity)', color: colors.textColor },
                        ticks: { color: colors.textColor },
                        grid: { color: colors.gridColor }
                    },
                    y: {
                        type: 'linear',
                        min: 0,
                        max: 1.02,
                        title: { display: true, text: 'True Positive Rate (Sensitivity / Recall)', color: colors.textColor },
                        ticks: { color: colors.textColor },
                        grid: { color: colors.gridColor }
                    }
                }
            }
        });
    }

    // 4. Feature Importance Horizontal Bar Chart (MDI Impurity + Permutation)
    renderFeatureImportance(canvasId, impurityData, permutationData) {
        this.destroyChart(canvasId);
        const canvas = document.getElementById(canvasId);
        if (!canvas) return;

        const ctx = canvas.getContext('2d');
        const colors = this.getColors();

        // Sort by primary importance (impurity or permutation)
        const primaryData = (impurityData && impurityData.length > 0) ? impurityData : permutationData;
        const topFeatures = primaryData.slice(0, 15); // Show top 15 features for clarity

        const labels = topFeatures.map(f => f.feature);
        const impurityValues = topFeatures.map(f => {
            const match = impurityData.find(item => item.feature === f.feature);
            return match ? Number((match.importance * 100).toFixed(2)) : 0;
        });

        const permutationValues = topFeatures.map(f => {
            const match = (permutationData || []).find(item => item.feature === f.feature);
            return match ? Number((match.importance * 100).toFixed(2)) : 0;
        });

        this.instances[canvasId] = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels,
                datasets: [
                    {
                        label: 'Gini Impurity (MDI) %',
                        data: impurityValues,
                        backgroundColor: 'rgba(59, 130, 246, 0.8)',
                        borderColor: '#3b82f6',
                        borderWidth: 1.5,
                        borderRadius: 4
                    },
                    {
                        label: 'Permutation Importance %',
                        data: permutationValues,
                        backgroundColor: 'rgba(16, 185, 129, 0.8)',
                        borderColor: '#10b981',
                        borderWidth: 1.5,
                        borderRadius: 4
                    }
                ]
            },
            options: {
                indexAxis: 'y',
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        position: 'top',
                        labels: { color: colors.textColor }
                    },
                    tooltip: {
                        callbacks: {
                            label: (context) => `${context.dataset.label}: ${context.raw}%`
                        }
                    }
                },
                scales: {
                    x: {
                        beginAtZero: true,
                        title: { display: true, text: 'Relative Importance (%)', color: colors.textColor },
                        ticks: { color: colors.textColor },
                        grid: { color: colors.gridColor }
                    },
                    y: {
                        ticks: { color: colors.textColor },
                        grid: { display: false }
                    }
                }
            }
        });
    }

    // 5. Accuracy vs Number of Trees Line Chart
    renderTreesVsAccuracy(canvasId, cumulativeCurve, baselineAccuracy) {
        this.destroyChart(canvasId);
        const canvas = document.getElementById(canvasId);
        if (!canvas) return;

        const ctx = canvas.getContext('2d');
        const colors = this.getColors();

        const labels = cumulativeCurve.map(c => `Tree ${c.treeCount}`);
        const accuracies = cumulativeCurve.map(c => Number((c.accuracy * 100).toFixed(2)));
        const baselineData = cumulativeCurve.map(() => Number((baselineAccuracy * 100).toFixed(2)));

        this.instances[canvasId] = new Chart(ctx, {
            type: 'line',
            data: {
                labels: labels,
                datasets: [
                    {
                        label: 'Cumulative Test Accuracy %',
                        data: accuracies,
                        borderColor: '#10b981',
                        backgroundColor: 'rgba(16, 185, 129, 0.1)',
                        fill: true,
                        tension: 0.2,
                        pointRadius: cumulativeCurve.length > 40 ? 1 : 3,
                        pointHoverRadius: 6,
                        borderWidth: 2.5
                    },
                    {
                        label: `Naive Baseline (${(baselineAccuracy * 100).toFixed(1)}%)`,
                        data: baselineData,
                        borderColor: 'rgba(239, 68, 68, 0.7)',
                        borderDash: [6, 4],
                        borderWidth: 2,
                        pointRadius: 0,
                        fill: false
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        position: 'top',
                        labels: { color: colors.textColor }
                    },
                    tooltip: {
                        callbacks: {
                            label: (context) => `${context.dataset.label}: ${context.raw}%`
                        }
                    }
                },
                scales: {
                    x: {
                        title: { display: true, text: 'Ensemble Tree Count', color: colors.textColor },
                        ticks: {
                            color: colors.textColor,
                            maxTicksLimit: 12
                        },
                        grid: { color: colors.gridColor }
                    },
                    y: {
                        title: { display: true, text: 'Accuracy (%)', color: colors.textColor },
                        ticks: { color: colors.textColor },
                        grid: { color: colors.gridColor }
                    }
                }
            }
        });
    }

    // 6. Prediction Probabilities Bar Chart
    renderPredictionProbabilities(canvasId, probabilities, predictedClass) {
        this.destroyChart(canvasId);
        const canvas = document.getElementById(canvasId);
        if (!canvas) return;

        const ctx = canvas.getContext('2d');
        const colors = this.getColors();

        const labels = Object.keys(probabilities);
        const values = labels.map(l => Number((probabilities[l] * 100).toFixed(2)));

        const backgroundColors = labels.map(l =>
            String(l) === String(predictedClass) ? 'rgba(16, 185, 129, 0.85)' : 'rgba(59, 130, 246, 0.5)'
        );
        const borderColors = labels.map(l =>
            String(l) === String(predictedClass) ? '#10b981' : '#3b82f6'
        );

        this.instances[canvasId] = new Chart(ctx, {
            type: 'bar',
            data: {
                labels: labels.map(l => `Class: ${l}`),
                datasets: [{
                    label: 'Class Probability %',
                    data: values,
                    backgroundColor: backgroundColors,
                    borderColor: borderColors,
                    borderWidth: 2,
                    borderRadius: 6
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        callbacks: {
                            label: (context) => `Vote Confidence: ${context.raw}%`
                        }
                    }
                },
                scales: {
                    y: {
                        beginAtZero: true,
                        max: 100,
                        title: { display: true, text: 'Probability (%)', color: colors.textColor },
                        ticks: { color: colors.textColor },
                        grid: { color: colors.gridColor }
                    },
                    x: {
                        ticks: { color: colors.textColor },
                        grid: { display: false }
                    }
                }
            }
        });
    }
}

if (typeof module !== 'undefined' && module.exports) {
    module.exports = { AppCharts };
} else if (typeof window !== 'undefined') {
    window.AppCharts = AppCharts;
}
