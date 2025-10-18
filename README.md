A brief summary of your modeling pipeline

To be honest, it was very haphazard, and not well structured. I mostly just played around with the data until I found something that I thought I liked. I knew I wanted to test several different models, so I decided to clean the data, then split out into different workbooks to have a little bit more structure. From there, what I used depended on the model. 

I also split the data into an 80-20 training, testing split, but waited to test till I had the "best" model for each of the different model types I worked on. In order to select the best model I internally cross validated using K-fold CV, and took the F1 score Standard Deviation and Means for the models and decided which was best. 

For Lasso Regression, I looked for conversion then used grid-search to find the "best" regularization parameter. Then I looked for the optimal decision P-value based on what maximized the F1 score. After that I trained the model on X and evaluated on the entire training dataset as well as CV. 

For KNN I used a much more manual process to search for the optimal parameters. It wasn't my best work, but I noticed the Grid-search CV was essentially just returning the lowest K regardless. I think this was ultimately part of the reason why I went with Lasso Regresison at the end. I also tested several different Ks with some K-fold cross validation to look for patterns, and choose the right one. 

I ended up using the Lasso Regression with C (inverted regularization parameter) = 0.3, and a decision threshold p = 0.12. This lead to an F1 score of 0.339833 on my test dataset, True Positive Rate: 0.60396, and False Positive Rate: 0.0839012. My AUC (Precision Recall Curve) was 0.32462, and my ROC AUC was 0.89169. 

I learned that I need to be much more organized going into these sort of things. I spent a TON of time cleaning the data and figuring out what I even wanted to do in the first place. That led me to dropping time going down rabit holes, and testing models that either didn't perform well, or I didn't have the coding skills to execute properly (I tried to do a forwards model selection process for an un-regularized logistic regression, that I couldn't quite make work). I also think in general I just need to get a lot better at coding. I feel like I have the ability to understand all of the concepts in this class, especially if I shift my focus on them, but most of my time was spent trying to figure out how to do things (data cleaning, using SKlearn which I hadn't up to this point), and not a lot of it was spend on actual execution and evaluation, just out of pure necessity. Also I had diffuculties submitting to Kagle, but figured it out late. 


I couldn't see myself on the leaderboard but I was able to submit and would be around 76-77
![Screenshot Kaggle Score](Screenshot 2025-10-17 at 10.44.38 PM.png) 
![Screenshot of Where I'd be on the Leaderboard](Screenshot 2025-10-17 at 11.00.55 PM.png) 


