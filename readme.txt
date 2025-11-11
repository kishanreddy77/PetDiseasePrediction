# Pet Disease Prediction Mini Project

## Project Overview
This project uses machine learning (Random Forest) to predict animal diseases from symptoms and health data. Input is via a user-friendly GUI with dropdowns and clear instructions.

## Dataset
- Source: [Mention Kaggle/your source]
- Fields: Animal Type, Breed, Symptoms, Duration, Heart Rate, etc.
- Limitation: Small size, synthetic data, limited class balance.

## Using the GUI
- Run `python gui_predict.py`.
- Fill out all fields using dropdown menus.
- Click **Predict Disease** to see predictions and confidence.
- Click **Clear All** to reset inputs.
- All predictions are saved in `prediction_log.csv`.

## Requirements
- Python 3.x
- Tkinter (comes with Python)
- Pandas, scikit-learn



Here are **expected viva/presentation questions** and strong sample answers in a Q&A format for your ML mini project on Pet Disease Prediction. These will help you and your friends look confident, thorough, and professional during your presentation.

***

### **1. What is the objective of your project?**
**A:**  
The objective is to create a machine learning system that predicts pet diseases based on symptoms and some animal information, providing guidance to pet owners and possibly supporting veterinary professionals.

***

### **2. What dataset did you use and where did you get it?**
**A:**  
We used a dataset of animal disease cases, including fields like animal type, breed, symptoms, duration, and confirmed disease. The data was sourced from Kaggle and possibly other open datasets. We preprocessed it to suit our ML pipeline.

***

### **3. What are the main features (columns) in your dataset?**
**A:**  
Main features include: Animal_Type, Breed, Age, Gender, Symptoms 1–4, Duration, clinical signs (Appetite Loss, Vomiting, Diarrhea, Coughing, Labored Breathing, etc.), vital signs (Body Temperature, Heart Rate), and Disease Prediction as the label.

***

### **4. Which machine learning model did you use and why?**
**A:**  
We used a Random Forest classifier after testing Decision Tree and XGBoost. Random Forest performed best on our dataset, balancing accuracy and generalization, since the dataset had many classes and limited data per disease.

***

### **5. What was your model’s accuracy? Is it good?**
**A:**  
Our test accuracy was about 51%. For our many-class classification problem with real-world clinical data, this is significantly better than random. Achieving much higher accuracy would require more and cleaner data.

***

### **6. What preprocessing steps did you apply to your data?**
**A:**  
We grouped rare diseases as "Other," encoded categorical features using one-hot encoding, filled missing values with the mode, and split the data into training and testing sets.

***

### **7. How does your GUI work?**
**A:**  
Our GUI allows users to select symptoms and animal info from dropdowns for error-free entry. It predicts disease using the trained model, shows predicted probability, and even provides care advice or next steps.

***

### **8. How does the prediction advice feature work?**
**A:**  
We attempted to use Google’s Gemini API to generate treatment guidance. If that fails, we show expert-written static advice mapped to diseases.

***

### **9. What are the limitations of your project?**
**A:**  
- Limited dataset size and representation
- Accuracy is sufficient but not perfect; more data and veterinary domain features would improve it
- Some diseases are rare, making reliable prediction difficult

***

### **10. How would you improve the project further?**
**A:**  
- Get more robust, larger veterinary datasets
- Integrate symptom severity, real-time lab results, or owner-uploaded pictures
- Add advanced ensemble models or deep learning for richer features
- More user-friendly GUI features and better treatment APIs

***

### **11. What is one drawback of Random Forest in this case?**
**A:**  
Random Forest may not capture complex temporal or correlated symptom progression as well as some sequence models, and can be less interpretable as class count grows.

***

### **12. What is the main practical benefit of your project?**
**A:**  
It can help pet owners get fast, preliminary advice when they notice symptoms, potentially prompting faster veterinary attention.

***

### **13. How is overfitting avoided in your approach?**
**A:**  
Random Forests use averaging over many trees, which reduces variance. We also used parameter tuning and did not report training accuracy, only test accuracy.

***

### **14. What is one ethical concern when using ML for medical/vet diagnosis?**
**A:**  
Risks include false positives/negatives that could mislead pet owners—hence, our system always advises users to consult a veterinarian for any serious or unclear cases.

***

**Pro Tip:**  
- Speak clearly, support each other, and demo the GUI using the auto-fill feature.
- If a teacher asks something unexpected, relate your answer back to your workflow and learning.

If you want more advanced/detailed questions, let me know your target (technical, semi-technical, or non-technical)! Good luck—you’re ready! 