FROM nginx:alpine

COPY frontend/ /usr/share/nginx/html/

# Inject API_BASE at runtime via env substitution
RUN apk add --no-cache gettext

COPY frontend/nginx.conf /etc/nginx/conf.d/default.conf

EXPOSE 3000

CMD ["nginx", "-g", "daemon off;"]
