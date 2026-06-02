from django.urls import path
from . import views

urlpatterns = [
    path('', views.home, name='home'),
    path('login/', views.login_view, name='login'),
    path('signup/', views.signup_view, name='signup'),
    path('logout/', views.logout_view, name='logout'),
    path('contact/', views.contact, name='contact'),
    path('about/', views.about, name='about'),
    path('how-it-works/', views.how_it_works, name='how_it_works'),
    path('chat-answer/', views.chat_answer, name='chat_answer'),
    path('disease/', views.disease, name='disease'),

    # ✅ Camera capture → AI prediction (AJAX/JSON)
     path('camera-predict/', views.camera_predict, name='camera_predict'),
]