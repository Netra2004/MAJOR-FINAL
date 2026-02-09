document.getElementById('uploadForm').addEventListener('submit', async function(e) {
    e.preventDefault();
    const formData = new FormData(this);
    const resultDiv = document.getElementById('result');

    try {
        const response = await fetch('/upload', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (response.ok) {
            resultDiv.className = 'result success';
            let html = `<strong>Predictions:</strong><br>`;
            // Display all emotion probabilities
            for (const [emotion, prob] of Object.entries(data.all)) {
                const percentage = (prob * 100).toFixed(2);
                html += `
                <div class="emotion-bar">
                    <div class="emotion-label">${emotion}:</div>
                    <div class="bar-container">
                        <div class="bar" style="width: ${percentage}%"></div>
                    </div>
                    <div class="percentage">${percentage}%</div>
                </div>
                `;
            }
            resultDiv.innerHTML = html;
        } else {
            resultDiv.className = 'result error';
            resultDiv.textContent = data.error || 'An error occurred';
        }
        resultDiv.style.display = 'block';
    } catch (error) {
        resultDiv.className = 'result error';
        resultDiv.textContent = 'Network error. Please try again.';
        resultDiv.style.display = 'block';
    }
});
