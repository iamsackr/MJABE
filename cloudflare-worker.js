// Cloudflare Worker for manthanjankari.com
// Routes to attach in Cloudflare Workers -> Settings -> Domains & Routes:
// 1) en.manthanjankari.com/firebase-messaging-sw.js
// 2) en.manthanjankari.com/<YOUR_INDEXNOW_KEY>.txt  (optional)

const INDEXNOW_KEY = "f7c2a9e4d1b8406392e5a7c1d8b4f309";

const SW_JS = `importScripts('https://www.gstatic.com/firebasejs/10.14.1/firebase-app-compat.js');
importScripts('https://www.gstatic.com/firebasejs/10.14.1/firebase-messaging-compat.js');

firebase.initializeApp({
  apiKey: "AIzaSyCD4S_WKHZFxaMkEIT4Q5Inb5e-jr6O1co",
  authDomain: "manthan-jankari-46c54.firebaseapp.com",
  projectId: "manthan-jankari-46c54",
  storageBucket: "manthan-jankari-46c54.firebasestorage.app",
  messagingSenderId: "613224369601",
  appId: "1:613224369601:web:7f5cb34fe8d43072477340"
});

const messaging = firebase.messaging();

messaging.onBackgroundMessage((payload) => {
  const notif = payload.notification || {};
  const title = notif.title || 'Manthan Jankari';
  const options = {
    body: notif.body || 'Read the latest breaking update',
    icon: 'https://en.manthanjankari.com/favicon.ico',
    data: { url: (payload.data && payload.data.url) || 'https://en.manthanjankari.com/' }
  };
  if (notif.image) options.image = notif.image;
  self.registration.showNotification(title, options);
});

self.addEventListener('notificationclick', (event) => {
  event.notification.close();
  const targetUrl = (event.notification.data && event.notification.data.url) || 'https://en.manthanjankari.com/';
  event.waitUntil(clients.openWindow(targetUrl));
});
`;

export default {
  async fetch(request) {
    const url = new URL(request.url);
    if (url.pathname === "/firebase-messaging-sw.js") {
      return new Response(SW_JS, {
        headers: {
          "content-type": "application/javascript; charset=utf-8",
          "cache-control": "public, max-age=3600"
        }
      });
    }
    if (INDEXNOW_KEY && url.pathname === `/${INDEXNOW_KEY}.txt`) {
      return new Response(INDEXNOW_KEY, {
        headers: { "content-type": "text/plain; charset=utf-8" }
      });
    }
    return fetch(request);
  }
};
