
from django.urls import path
from . import views

urlpatterns = [
    path('',views.index,name='index'),
    path('asd/',views.asd,name='asd'),
    path('result/',views.result,name="result"),
    path('about/',views.about,name="about")
   

   
] 
