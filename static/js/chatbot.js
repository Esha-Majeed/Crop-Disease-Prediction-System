document.addEventListener('DOMContentLoaded', function() {
  // Elements in the new inline chat widget
  const closeBtn = document.querySelector('#chat-widget .chat-close');
  const sendBtn = document.getElementById('chat-send');
  const input = document.getElementById('chat-input');
  const body = document.getElementById('chat-messages');

  // Close chat widget
  if (closeBtn) {
    closeBtn.addEventListener('click', () => {
      const widget = document.getElementById('chat-widget');
      widget.classList.add('hidden');
    });
  }

  // Send message on button click
  sendBtn.addEventListener('click', sendMessage);

  // Send on Enter key (without Shift)
  input.addEventListener('keypress', function(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  });

  function appendMessage(content, sender) {
    const msgDiv = document.createElement('div');
    msgDiv.className = 'message ' + sender;
    const span = document.createElement('span');
    span.textContent = content;
    msgDiv.appendChild(span);
    body.appendChild(msgDiv);
    body.scrollTop = body.scrollHeight;
  }

  function sendMessage() {
    const question = input.value.trim();
    if (!question) return;
    appendMessage(question, 'user');
    input.value = '';
    // Call backend
    fetch('/chat-answer/', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-CSRFToken': getCookie('csrftoken') },
      body: JSON.stringify({ question })
    })
      .then(res => res.json())
      .then(data => {
        const answer = data.answer || 'I am still learning. Please try again later.';
        appendMessage(answer, 'bot');
      })
      .catch(() => {
        appendMessage('Error connecting to server.', 'bot');
      });
  }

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
  const toggle = document.getElementById('chatbotToggle');
  const windowEl = document.getElementById('chatbotWindow');
  const closeBtn = document.getElementById('closeChat');
  const sendBtn = document.getElementById('sendBtn');
  const input = document.getElementById('chatInput');
  const body = document.getElementById('chatbotBody');

  toggle.addEventListener('click', () => {
    windowEl.classList.add('active');
  });
  closeBtn.addEventListener('click', () => {
    windowEl.classList.remove('active');
  });
  sendBtn.addEventListener('click', sendMessage);
  input.addEventListener('keypress', function(e) {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  });

  function appendMessage(content, sender) {
    const msgDiv = document.createElement('div');
    msgDiv.className = 'message ' + sender;
    const span = document.createElement('span');
    span.textContent = content;
    msgDiv.appendChild(span);
    body.appendChild(msgDiv);
    body.scrollTop = body.scrollHeight;
  }

  function sendMessage() {
    const question = input.value.trim();
    if (!question) return;
    appendMessage(question, 'user');
    input.value = '';
    // Placeholder response
    fetch('/chat-answer/', {
      method: 'POST',
      headers: {'Content-Type': 'application/json', 'X-CSRFToken': getCookie('csrftoken')},
      body: JSON.stringify({question})
    })
    .then(res => res.json())
    .then(data => {
      const answer = data.answer || 'I am still learning. Please try again later.';
      appendMessage(answer, 'bot');
    })
    .catch(() => {
      appendMessage('Error connecting to server.', 'bot');
    });
  }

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
