{
 "cells": [
  {
   "cell_type": "code",
   "execution_count": 57,
   "id": "592db83e-0a5e-495a-bd49-933e1446bff5",
   "metadata": {},
   "outputs": [],
   "source": [
    "## Import Packages\n",
    "import numpy as np\n",
    "import pandas as pd\n",
    "import matplotlib.pyplot as plt\n",
    "import statsmodels.api as sm\n",
    "\n",
    "from sklearn.model_selection import cross_val_score, KFold, train_test_split, GridSearchCV\n",
    "\n",
    "from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report, auc, precision_recall_curve, roc_curve, f1_score, roc_auc_score\n",
    "\n",
    "from sklearn.neighbors import KNeighborsClassifier\n",
    "\n",
    "from sklearn.linear_model import LogisticRegression, LogisticRegressionCV\n",
    "\n",
    "from sklearn.metrics import confusion_matrix, roc_auc_score, ConfusionMatrixDisplay, classification_report, auc, precision_recall_curve, roc_curve, f1_score\n",
    "\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": 58,
   "id": "45c8538e-9e5a-4988-97d1-66352b0ef93a",
   "metadata": {},
   "outputs": [],
   "source": [
    "Data_Train_Y = pd.read_csv('StrokeTrainY.csv')\n",
    "Data_Train_X = pd.read_csv('StrokeTrainX.csv')\n",
    "\n",
    "Data_Test_Y = pd.read_csv('StrokeTestY.csv')\n",
    "Data_Test_X = pd.read_csv('StrokeTestX.csv')"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "b7300c11-c42c-4bca-9105-46bf37fe8358",
   "metadata": {},
   "outputs": [],
   "source": []
  },
  {
   "cell_type": "code",
   "execution_count": 60,
   "id": "bad76595-058d-440c-a077-306a1961a201",
   "metadata": {},
   "outputs": [
    {
     "ename": "AttributeError",
     "evalue": "'numpy.ndarray' object has no attribute 'to_numpy'",
     "output_type": "error",
     "traceback": [
      "\u001b[0;31m---------------------------------------------------------------------------\u001b[0m",
      "\u001b[0;31mAttributeError\u001b[0m                            Traceback (most recent call last)",
      "Cell \u001b[0;32mIn[60], line 1\u001b[0m\n\u001b[0;32m----> 1\u001b[0m Data_Train_X \u001b[38;5;241m=\u001b[39m \u001b[43mData_Train_X\u001b[49m\u001b[38;5;241;43m.\u001b[39;49m\u001b[43mto_numpy\u001b[49m()\n\u001b[1;32m      2\u001b[0m Data_Train_Y \u001b[38;5;241m=\u001b[39m Data_Train_Y\u001b[38;5;241m.\u001b[39mto_numpy()\u001b[38;5;241m.\u001b[39mravel()\n\u001b[1;32m      4\u001b[0m Data_Test_X \u001b[38;5;241m=\u001b[39m Data_Test_X\u001b[38;5;241m.\u001b[39mto_numpy()\n",
      "\u001b[0;31mAttributeError\u001b[0m: 'numpy.ndarray' object has no attribute 'to_numpy'"
     ]
    }
   ],
   "source": [
    "Data_Train_X = Data_Train_X.to_numpy()\n",
    "Data_Train_Y = Data_Train_Y.to_numpy().ravel()\n",
    "\n",
    "Data_Test_X = Data_Test_X.to_numpy()\n",
    "Data_Test_Y = Data_Test_Y.to_numpy().ravel()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "4218a5b0-77a8-4ea0-8c64-c8939301d33e",
   "metadata": {},
   "outputs": [],
   "source": [
    "Xlasso = Data_Train_X - Data_Train_X.mean (0)[None ,:]\n",
    "X_scale = Data_Train_X.std (0)\n",
    "Xlasso = Xlasso / X_scale[None ,:]\n",
    "\n",
    "TestXLasso  = Data_Test_X - Data_Test_X.mean (0)[None ,:]\n",
    "X_scale = Data_Test_X.std (0)\n",
    "TestXLasso = TestXLasso / X_scale[None ,:]"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "9083c8ca-1682-4a79-8d4d-8fa8a2032a90",
   "metadata": {},
   "outputs": [],
   "source": [
    "def EvalModel(Xtr,ytr, Xtst, ytst, model,p=0.15):\n",
    "    model.fit(Xtr,ytr)\n",
    "    y_prob = model.predict_proba(Xtst)[:,1]\n",
    "    y_pred = (y_prob >= p)\n",
    "    y_pred = y_pred.astype(int)\n",
    "    \n",
    "    fpr, tpr, thresholds = roc_curve(ytst, y_prob)\n",
    "    AUC_ROC= auc(fpr, tpr)\n",
    "    \n",
    "    precision, recall, thresholds = precision_recall_curve(ytst, y_prob)\n",
    "    AUC_PR= auc(recall, precision)\n",
    "\n",
    "    F1 = f1_score(ytst, y_pred)\n",
    "    AUC = roc_auc_score(ytst, y_prob)\n",
    "    \n",
    "    ClassReport = classification_report(ytst,y_pred)\n",
    "    \n",
    "    ConMatrix = confusion_matrix(ytst,y_pred)\n",
    "    Classes = model.classes_\n",
    "    ConMatrixPlt = ConfusionMatrixDisplay(confusion_matrix = ConMatrix, display_labels = Classes)\n",
    "    \n",
    "    tn = ConMatrix[0][0]\n",
    "    fp = ConMatrix[0][1]\n",
    "    fn = ConMatrix[1][0]\n",
    "    tp = ConMatrix[1][1]\n",
    "    \n",
    "    TPR = tp/(tp+fn)\n",
    "    FPR = fp/(fp+tn)\n",
    "    TNR = tn/(tn+fp)\n",
    "    FNR = fn/(fn+tp)\n",
    "\n",
    "    return TPR, FPR, TNR, FNR, ConMatrixPlt, ClassReport, ConMatrix, AUC, F1, AUC_PR, AUC_ROC, y_pred, y_prob, fpr, tpr, precision, recall"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "e2cf4d30-07fe-4d4b-8f59-e423f31cc86a",
   "metadata": {},
   "outputs": [],
   "source": [
    "## K = 30\n",
    "KNN30 = KNeighborsClassifier(n_neighbors=30)\n",
    "(\n",
    "    KNNTPR30, KNNFPR30, KNNTNR30, KNNFNR30, KNNConMatrixPlt30, KNNClassReport30, \n",
    "    KNNConMatrix30, KNNAUC30, KNNF130, KNNAUC_PR30, KNNAUC_ROC30, KNNy_pred30, \n",
    "    KNNy_prob30, KNNfpr30, KNNtpr30, KNNprecision30, KNNrecall30\n",
    ")= EvalModel(Data_Train_X, Data_Train_Y, Data_Test_X, Data_Test_Y, KNN30, p = 0.17)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "a72316e8-b7a4-4f20-8a43-75378297d1a1",
   "metadata": {},
   "outputs": [],
   "source": [
    "KNNConMatrixPlt30.plot()\n",
    "plt.title(\"Confusion Matrix\")\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "1c76897c-d073-485c-9559-b701db5df889",
   "metadata": {},
   "outputs": [],
   "source": [
    "plt.plot([0,1],[0,1],'--')\n",
    "plt.plot(KNNfpr30, KNNtpr30)\n",
    "plt.xlabel(\"FPR\")\n",
    "plt.ylabel(\"TPR\")\n",
    "plt.title(\"ROC Curve\")\n",
    "plt.xlim(0, 1)\n",
    "plt.ylim(0, 1.1)\n",
    "plt.show()\n",
    "print(KNNAUC_ROC30)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "70a6acf5-c349-492b-878f-b3c09ce6595c",
   "metadata": {},
   "outputs": [],
   "source": [
    "plt.plot(KNNrecall30, KNNprecision30)\n",
    "plt.xlabel(\"Recall\")\n",
    "plt.ylabel(\"Precision\")\n",
    "plt.title(\"Precision-Recall Curve\")\n",
    "plt.xlim(0, 1)\n",
    "plt.ylim(0, 1)\n",
    "plt.show()\n",
    "print(KNNAUC_PR30)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "15cdf881-424b-43e1-ae1a-86b8936bd212",
   "metadata": {},
   "outputs": [],
   "source": [
    "print(\"True Positive Rate:\" f\"{KNNTPR30:.6}\")\n",
    "print(\"False Positive Rate:\" f\"{KNNFPR30:.6}\")\n",
    "print(\"True Negative Rate:\" f\"{KNNTNR30:.6}\")\n",
    "print(\"False Negative Rate:\" f\"{KNNFNR30:.6}\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "f301d22c-cce9-46bb-a1e2-088a45aea2b5",
   "metadata": {},
   "outputs": [],
   "source": [
    "print(\"F1 Score:\" f\"{KNNF130:.6}\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "41d21397-8388-4cb6-b76b-0c6bf1a74971",
   "metadata": {},
   "outputs": [],
   "source": [
    "modellasso = LogisticRegression(max_iter=1000,penalty='l1',C=0.3 ,solver='liblinear', random_state = 100)\n",
    "(\n",
    "    LassoRegTPR, LassoRegFPR, LassoRegTNR, LassoRegFNR, LassoRegConMatrixPlt, LassoRegClassReport, \n",
    "    LassoRegConMatrix, LassoRegAUC, LassoRegF1, LassoRegAUC_PR, LassoRegAUC_ROC, LassoRegy_pred, \n",
    "    LassoRegy_prob, LassoRegfpr, LassoRegtpr, LassoRegprecision, LassoRegrecall \n",
    ")= EvalModel(Xlasso, Data_Train_Y, TestXLasso, Data_Test_Y, modellasso, p= 0.12)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "b27f4340-bfe5-47bb-bfd2-2153e67527a8",
   "metadata": {},
   "outputs": [],
   "source": [
    "LassoRegConMatrixPlt.plot()\n",
    "plt.title(\"Confusion Matrix\")\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "c8103f07-f9c9-42f1-a724-e1f34cd7a4e8",
   "metadata": {},
   "outputs": [],
   "source": [
    "plt.plot([0,1],[0,1],'--')\n",
    "plt.plot(LassoRegfpr, LassoRegtpr)\n",
    "plt.xlabel(\"FPR\")\n",
    "plt.ylabel(\"TPR\")\n",
    "plt.title(\"ROC Curve\")\n",
    "plt.xlim(0, 1)\n",
    "plt.ylim(0, 1.1)\n",
    "plt.show()\n",
    "print(LassoRegAUC_ROC)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "05139555-e68b-4d6d-b60f-416a3d08a75c",
   "metadata": {},
   "outputs": [],
   "source": [
    "plt.plot(LassoRegrecall, LassoRegprecision)\n",
    "plt.xlabel(\"Recall\")\n",
    "plt.ylabel(\"Precision\")\n",
    "plt.title(\"Precision-Recall Curve\")\n",
    "plt.xlim(0, 1)\n",
    "plt.ylim(0, 1)\n",
    "plt.show()\n",
    "print(LassoRegAUC_PR)"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "f40ce77d-f013-44af-8618-cad9489bec3f",
   "metadata": {},
   "outputs": [],
   "source": [
    "print(\"True Positive Rate:\" f\"{LassoRegTPR:.6}\")\n",
    "print(\"False Positive Rate:\" f\"{LassoRegFPR:.6}\")\n",
    "print(\"True Negative Rate:\" f\"{LassoRegTNR:.6}\")\n",
    "print(\"False Negative Rate:\" f\"{LassoRegFNR:.6}\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "c4ee50f1-02bc-41a7-91c8-ccaebf557773",
   "metadata": {},
   "outputs": [],
   "source": [
    "print(\"F1 Score:\" f\"{LassoRegF1:.6}\")"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "9281ffb9-f7d2-4b45-8299-7fc26ff27868",
   "metadata": {},
   "outputs": [],
   "source": [
    "KagleDataTest = pd.read_csv('StrokeKagleTest.csv')\n",
    "KagleDataTest = KagleDataTest.to_numpy()"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "4a35a00b-4881-4b7f-925a-e665755a54b6",
   "metadata": {},
   "outputs": [],
   "source": [
    "KagleLassoX  = KagleDataTest - KagleDataTest.mean (0)[None ,:]\n",
    "X_scale = KagleDataTest.std (0)\n",
    "KagleLassoX = KagleLassoX / X_scale[None ,:]"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "0648c0e6-89b2-4fa7-bb5d-52b66a6d7e86",
   "metadata": {},
   "outputs": [],
   "source": [
    "modellasso = LogisticRegression(max_iter=1000,penalty='l1',C=0.3 ,solver='liblinear', random_state = 100)\n",
    "modellasso.fit(Xlasso, Data_Train_Y)\n",
    "p = 0.12\n",
    "\n",
    "y_prob = modellasso.predict_proba(KagleLassoX)[:,1]\n",
    "y_pred = (y_prob >= p)\n",
    "y_pred = y_pred.astype(int)\n",
    "\n"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "14d54a17-fe71-4141-a7e0-bad06e5ecf3b",
   "metadata": {},
   "outputs": [],
   "source": [
    "print(type(y_pred))\n",
    "print(y_pred[:10]) "
   ]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "id": "6b83b51e-61bc-4456-904b-3d27feceacbe",
   "metadata": {},
   "outputs": [],
   "source": [
    "ID = range(1, len(y_prob) + 1)\n",
    "TARGET = y_pred\n",
    "\n",
    "submission = pd.DataFrame({\n",
    "    'id': ID,\n",
    "    'TARGET': TARGET\n",
    "})\n",
    "\n",
    "submission.to_csv('predictions.csv', index=False, encoding='utf-8')\n"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3 (ipykernel)",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.11.13"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
