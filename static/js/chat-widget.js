// static/js/chat-widget.js
document.addEventListener('DOMContentLoaded', function() {
  const toggleBtn = document.getElementById('chat-widget-toggle');
  const widget = document.getElementById('chat-widget');
  const closeBtn = document.getElementById('chat-close-btn');
  const sendBtn = document.getElementById('chat-send');
  const input = document.getElementById('chat-input');
  const messagesDiv = document.getElementById('chat-messages');

  if (!toggleBtn || !widget) return;

  // Open widget
  toggleBtn.addEventListener('click', function() {
    if (widget.classList.contains('active')) {
      // Close widget
      widget.classList.add('hidden');
      widget.classList.remove('active');
      console.log('Chat widget toggled closed');
    } else {
      // Open widget
      widget.classList.remove('hidden');
      widget.classList.add('active');
      input.focus();
      console.log('Chat widget toggled open');
    }
  });

  // Close widget
  if (closeBtn) {
    closeBtn.addEventListener('click', function() {
      // Explicitly hide widget
      widget.classList.add('hidden');
      widget.classList.remove('active');
      console.log('Chat widget closed');
    });
  }

  // Append a message to the chat UI
  function appendMessage(text, sender) {
    const msgDiv = document.createElement('div');
    msgDiv.className = 'chat-message ' + sender;
    const span = document.createElement('span');
    span.textContent = text;
    msgDiv.appendChild(span);
    messagesDiv.appendChild(msgDiv);
    messagesDiv.scrollTop = messagesDiv.scrollHeight;
  }

  // Send the user question to the backend
  function sendMessage() {
    const question = input.value.trim();
    if (!question) return;
    appendMessage(question, 'user');
    input.value = '';
    fetch('/chat-answer/', {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        'X-CSRFToken': getCookie('csrftoken')
      },
      body: JSON.stringify({ question })
    })
      .then(res => res.json())
      .then(data => {
        const reply = data.response || data.answer || 'Sorry, I could not process that.';
        appendMessage(reply, 'bot');
      })
      .catch(() => {
        appendMessage('Error communicating with server.', 'bot');
      });
  }

  if (sendBtn) {
    sendBtn.addEventListener('click', sendMessage);
  }
  if (input) {
    input.addEventListener('keypress', function(e) {
      if (e.key === 'Enter' && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
      }
    });
  }

  // Helper to obtain CSRF token from cookies
  function getCookie(name) {
    let cookieValue = null;
    if (document.cookie && document.cookie !== '') {
      const cookies = document.cookie.split(';');
      for (let i = 0; i < cookies.length; i++) {
        const cookie = cookies[i].trim();
        if (cookie.substring(0, name.length + 1) === (name + '=')) {
          cookieValue = decodeURIComponent(cookie.substring(name.length + 1));
          break;
        }
      }
    }
    return cookieValue;
  }
});
