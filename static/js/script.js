
document.addEventListener('DOMContentLoaded', function() {
    // Initialize tooltips
    var tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'))
    var tooltipList = tooltipTriggerList.map(function (tooltipTriggerEl) {
        return new bootstrap.Tooltip(tooltipTriggerEl)
    });
    
    // Auto-dismiss alerts after 5 seconds
    const alerts = document.querySelectorAll('.alert');
    alerts.forEach(alert => {
        setTimeout(() => {
            const bsAlert = new bootstrap.Alert(alert);
            bsAlert.close();
        }, 5000);
    });
    
    // Real-time updates for admin dashboard
    if (document.getElementById('sentimentChart')) {
        setInterval(updateDashboardCharts, 30000); // Update every 30 seconds
    }
});

// Function to update dashboard charts with real-time data
function updateDashboardCharts() {
    fetch('/admin/api/sentiment-data')
        .then(response => response.json())
        .then(data => {
            updateSentimentChart(data);
        })
        .catch(error => {
            console.error('Error fetching real-time data:', error);
        });
}

// Function to update the sentiment chart
function updateSentimentChart(data) {
    console.log('Updating charts with new data:', data);
}

// Form validation enhancements
function validateForm(form) {
    let isValid = true;
    const inputs = form.querySelectorAll('input[required], select[required], textarea[required]');
    
    inputs.forEach(input => {
        if (!input.value.trim()) {
            isValid = false;
            highlightInvalidField(input);
        } else {
            removeHighlight(input);
        }
    });
    
    return isValid;
}

function highlightInvalidField(field) {
    field.classList.add('is-invalid');
}

function removeHighlight(field) {
    field.classList.remove('is-invalid');
}

// Password strength meter
function checkPasswordStrength(password) {
    let strength = 0;
    
    if (password.length >= 8) strength++;
    if (password.match(/[a-z]+/)) strength++;
    if (password.match(/[A-Z]+/)) strength++;
    if (password.match(/[0-9]+/)) strength++;
    if (password.match(/[!@#$%^&*(),.?":{}|<>]+/)) strength++;
    
    return strength;
}

// Chatbot functionality
function initChatbot() {
    const chatForm = document.getElementById('chat-form');
    const messageInput = document.getElementById('message-input');
    const chatContainer = document.getElementById('chat-container');
    
    if (chatForm) {
        chatForm.addEventListener('submit', function(e) {
            e.preventDefault();
            
            const message = messageInput.value.trim();
            if (message) {
                addMessageToChat('user', message);
                messageInput.value = '';
                
                // Send message to server
                fetch('/customer/chatbot', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/x-www-form-urlencoded',
                    },
                    body: new URLSearchParams({
                        'message': message
                    })
                })
                .then(response => response.json())
                .then(data => {
                    addMessageToChat('bot', data.response);
                })
                .catch(error => {
                    console.error('Error:', error);
                    addMessageToChat('bot', 'Sorry, I encountered an error. Please try again later.');
                });
            }
        });
    }
}

function addMessageToChat(sender, message) {
    const chatContainer = document.getElementById('chat-container');
    const messageDiv = document.createElement('div');
    messageDiv.className = `chat-message ${sender}-message mb-2`;
    
    const now = new Date();
    const timeString = now.toLocaleTimeString();
    
    messageDiv.innerHTML = `
        <div class="message-content">
            <strong>${sender === 'user' ? 'You' : 'Bank Assistant'}:</strong> ${message}
        </div>
        <div class="message-time" style="font-size: 0.8em; color: #6c757d;">${timeString}</div>
    `;
    
    chatContainer.appendChild(messageDiv);
    chatContainer.scrollTop = chatContainer.scrollHeight;
}

if (document.getElementById('chat-form')) {
    initChatbot();
}