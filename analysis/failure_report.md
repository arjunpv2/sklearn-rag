# Failure analysis

28 answerable questions. Hit = the answer span is inside a top-5 chunk. Ranks are checked up to 20.

## Summary (should match T2's Recall@5 and MRR)

| Variant | Recall@5 | MRR |
|---|---|---|
| fixed_dense | 0.821 | 0.634 |
| header_dense | 0.893 | 0.802 |
| header_hybrid | 0.893 | 0.747 |
| header_hybrid_rerank | 0.929 | 0.760 |

## Chunking: header-aware vs fixed (both dense)

Better: 9 | Worse: 2 | Unchanged: 17

### q008 (parameter): What does TargetEncoder do with categories it never saw during fit?

- Answer lives in: 7.3. Preprocessing data > 7.3.4. Encoding categorical features > 7.3.4.2. Target Encoder
- Why it may have happened: the right page (modules_preprocessing.html) is among header_dense's top 5; fixed_dense had the answer at rank 1, header_dense at rank 2
- fixed_dense top 5: modules_preprocessing.html | on the entire training set. It is discouraged to use this me...; modules_preprocessing.html | 10], dtype=object).T >>> enc = preprocessing.OneHotEncoder(m...; modules_preprocessing.html | and \(n_i\) is the number of observations with category \(i\...; modules_preprocessing.html | 2 features with respectively 3 categories each. When handle_...; modules_preprocessing.html | is the number of observations with \(Y=j\), \(n\) is the num...
- header_dense top 5: 7.3. Preprocessing data > 7.3.4. Encoding categorical features > 7.3.4.2. Target Encoder; 7.3. Preprocessing data > 7.3.4. Encoding categorical features > 7.3.4.2. Target Encoder; 7.3. Preprocessing data > 7.3.4. Encoding categorical features > 7.3.4.2. Target Encoder; 7.3. Preprocessing data > 7.3.4. Encoding categorical features > 7.3.4.2. Target Encoder; 7.3. Preprocessing data > 7.3.4. Encoding categorical features > 7.3.4.1. Infrequent categories

### q027 (multi-section): How do I tune the number of PCA components when PCA is one step inside a pipeline?

- Answer lives in: 7.1. Pipelines and composite estimators > 7.1.1. Pipeline: chaining estimators > 7.1.1.1. Usage > 7.1.1.1.4. Access to nested parameters
- Why it may have happened: the right page (modules_compose.html) is among header_dense's top 5; fixed_dense had the answer at rank 3, header_dense at rank 8
- fixed_dense top 5: modules_compose.html | PCA(n_components=10)), ('clf', SVC())]) >>> # The pca instan...; modules_compose.html | as lists or strings (although only a step of 1 is permitted)...; modules_compose.html | because it belongs to a particular sub-step. Parameters of t...; modules_compose.html | built using a list of (key, value) pairs, where the key is a...; modules_compose.html | X, use all steps except the last to transform the data, and ...
- header_dense top 5: 7.1. Pipelines and composite estimators > 7.1.1. Pipeline: chaining estimators > 7.1.1.2. Caching transformers: avoid repeated computation; 7.1. Pipelines and composite estimators > 7.1.1. Pipeline: chaining estimators > 7.1.1.2. Caching transformers: avoid repeated computation; 7.1. Pipelines and composite estimators > 7.1.1. Pipeline: chaining estimators > 7.1.1.1. Usage > 7.1.1.1.2. Access pipeline steps; 7.1. Pipelines and composite estimators > 7.1.1. Pipeline: chaining estimators > 7.1.1.1. Usage > 7.1.1.1.4. Access to nested parameters; 2.5. Decomposing signals in components (matrix factorization problems) > 2.5.1. Principal component analysis (PCA) > 2.5.1.2. Incremental PCA

## Fusion: hybrid (BM25 + dense, RRF) vs dense only

Better: 3 | Worse: 4 | Unchanged: 21

### q005 (concept): Why does a multiclass gradient boosting model train more trees than a binary one?

- Answer lives in: 1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking > 1.11.1. Gradient-boosted trees > 1.11.1.2. GradientBoostingClassifier and GradientBoostingRegressor
- Why it may have happened: the right page (modules_ensemble.html) is among header_hybrid's top 5; header_dense had the answer at rank 1, header_hybrid at rank 8
- header_dense top 5: 1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking > 1.11.1. Gradient-boosted trees > 1.11.1.2. GradientBoostingClassifier and GradientBoostingRegressor; 1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking > 1.11.1. Gradient-boosted trees > 1.11.1.2. GradientBoostingClassifier and GradientBoostingRegressor > 1.11.1.2.3. Mathematical formulation; 1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking > 1.11.1. Gradient-boosted trees > 1.11.1.2. GradientBoostingClassifier and GradientBoostingRegressor > 1.11.1.2.2. Controlling the tree size; 1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking > 1.11.1. Gradient-boosted trees > 1.11.1.1. Histogram-Based Gradient Boosting > 1.11.1.1.8. Why it’s faster; 1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking > 1.11.1. Gradient-boosted trees > 1.11.1.1. Histogram-Based Gradient Boosting
- header_hybrid top 5: 1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking > 1.11.1. Gradient-boosted trees > 1.11.1.1. Histogram-Based Gradient Boosting > 1.11.1.1.8. Why it’s faster; 1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking > 1.11.1. Gradient-boosted trees > 1.11.1.1. Histogram-Based Gradient Boosting > 1.11.1.1.8. Why it’s faster; 1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking > 1.11.1. Gradient-boosted trees > 1.11.1.1. Histogram-Based Gradient Boosting > 1.11.1.1.8. Why it’s faster; 1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking > 1.11.1. Gradient-boosted trees > 1.11.1.1. Histogram-Based Gradient Boosting > 1.11.1.1.1. Usage; 1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking > 1.11.2. Random forests and other randomized tree ensembles > 1.11.2.1. Random Forests

### q007 (concept): How can I stop test-set information from leaking in when I preprocess data and run cross-validation?

- Answer lives in: 11. Common pitfalls and recommended practices > 11.2. Data leakage > 11.2.1. How to avoid data leakage
- Why it may have happened: the right page (common_pitfalls.html) is among header_hybrid's top 5; header_dense had the answer at rank 1, header_hybrid at rank 2
- header_dense top 5: 11. Common pitfalls and recommended practices > 11.2. Data leakage > 11.2.1. How to avoid data leakage; 11. Common pitfalls and recommended practices > 11.2. Data leakage; 11. Common pitfalls and recommended practices > 11.2. Data leakage; 11. Common pitfalls and recommended practices > 11.2. Data leakage > 11.2.2. Data leakage during pre-processing; 11. Common pitfalls and recommended practices > 11.2. Data leakage > 11.2.2. Data leakage during pre-processing
- header_hybrid top 5: 11. Common pitfalls and recommended practices > 11.2. Data leakage; 11. Common pitfalls and recommended practices > 11.2. Data leakage > 11.2.1. How to avoid data leakage; 3.1. Cross-validation: evaluating estimator performance > 3.1.2. Cross validation iterators > 3.1.2.1. Cross-validation iterators for i.i.d. data > 3.1.2.1.3. Leave One Out (LOO); 3.1. Cross-validation: evaluating estimator performance > 3.1.2. Cross validation iterators > 3.1.2.1. Cross-validation iterators for i.i.d. data > 3.1.2.1.4. Leave P Out (LPO); 3.1. Cross-validation: evaluating estimator performance > 3.1.2. Cross validation iterators > 3.1.2.1. Cross-validation iterators for i.i.d. data > 3.1.2.1.1. K-fold

### q022 (comparison): What is the difference between grid search and randomized search for tuning hyperparameters?

- Answer lives in: 3.2. Tuning the hyper-parameters of an estimator
- Why it may have happened: the right page (modules_grid_search.html) is among header_hybrid's top 5; header_dense had the answer at rank 4, header_hybrid at rank 9
- header_dense top 5: 3.2. Tuning the hyper-parameters of an estimator > 3.2.2. Randomized Parameter Optimization; 3.2. Tuning the hyper-parameters of an estimator > 3.2.2. Randomized Parameter Optimization; 3.2. Tuning the hyper-parameters of an estimator > 3.2.2. Randomized Parameter Optimization; 3.2. Tuning the hyper-parameters of an estimator; 3.2. Tuning the hyper-parameters of an estimator > 3.2.1. Exhaustive Grid Search
- header_hybrid top 5: 3.2. Tuning the hyper-parameters of an estimator > 3.2.2. Randomized Parameter Optimization; 3.2. Tuning the hyper-parameters of an estimator > 3.2.2. Randomized Parameter Optimization; 3.2. Tuning the hyper-parameters of an estimator > 3.2.2. Randomized Parameter Optimization; 3.2. Tuning the hyper-parameters of an estimator > 3.2.1. Exhaustive Grid Search; 3.2. Tuning the hyper-parameters of an estimator > 3.2.1. Exhaustive Grid Search

### q029 (parameter): Which hyperparameter search classes can't report several metrics at the same time?

- Answer lives in: 3.2. Tuning the hyper-parameters of an estimator > 3.2.4. Tips for parameter search > 3.2.4.2. Specifying multiple metrics for evaluation
- Why it may have happened: the right page (modules_grid_search.html) is among header_hybrid's top 5; header_dense had the answer at rank 1, header_hybrid at rank 3
- header_dense top 5: 3.2. Tuning the hyper-parameters of an estimator > 3.2.4. Tips for parameter search > 3.2.4.2. Specifying multiple metrics for evaluation; 3.2. Tuning the hyper-parameters of an estimator > 3.2.4. Tips for parameter search > 3.2.4.5. Parallelism; 3.2. Tuning the hyper-parameters of an estimator > 3.2.1. Exhaustive Grid Search; 3.4. Metrics and scoring: quantifying the quality of predictions > 3.4.3. The scoring parameter: defining model evaluation rules > 3.4.3.3. Using multiple metric evaluation; 3.2. Tuning the hyper-parameters of an estimator > 3.2.4. Tips for parameter search > 3.2.4.3. Composite estimators and parameter spaces
- header_hybrid top 5: 3.2. Tuning the hyper-parameters of an estimator > 3.2.2. Randomized Parameter Optimization; 3.2. Tuning the hyper-parameters of an estimator > 3.2.4. Tips for parameter search > 3.2.4.3. Composite estimators and parameter spaces; 3.2. Tuning the hyper-parameters of an estimator > 3.2.4. Tips for parameter search > 3.2.4.2. Specifying multiple metrics for evaluation; 3.2. Tuning the hyper-parameters of an estimator > 3.2.4. Tips for parameter search > 3.2.4.1. Specifying an objective metric; 3.2. Tuning the hyper-parameters of an estimator > 3.2.2. Randomized Parameter Optimization

## Reranking: cross-encoder vs hybrid alone

Better: 7 | Worse: 4 | Unchanged: 17

### q003 (parameter): How can I add more trees to an already fitted gradient boosting model?

- Answer lives in: 1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking > 1.11.1. Gradient-boosted trees > 1.11.1.2. GradientBoostingClassifier and GradientBoostingRegressor > 1.11.1.2.1. Fitting additional weak-learners
- Why it may have happened: the right page (modules_ensemble.html) is among header_hybrid_rerank's top 5; header_hybrid had the answer at rank 1, header_hybrid_rerank at rank 2
- header_hybrid top 5: 1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking > 1.11.1. Gradient-boosted trees > 1.11.1.2. GradientBoostingClassifier and GradientBoostingRegressor > 1.11.1.2.1. Fitting additional weak-learners; 1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking > 1.11.2. Random forests and other randomized tree ensembles > 1.11.2.7. Fitting additional trees; 1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking > 1.11.1. Gradient-boosted trees > 1.11.1.2. GradientBoostingClassifier and GradientBoostingRegressor > 1.11.1.2.3. Mathematical formulation; 1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking > 1.11.1. Gradient-boosted trees > 1.11.1.2. GradientBoostingClassifier and GradientBoostingRegressor > 1.11.1.2.3. Mathematical formulation; 1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking > 1.11.1. Gradient-boosted trees > 1.11.1.2. GradientBoostingClassifier and GradientBoostingRegressor
- header_hybrid_rerank top 5: 1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking > 1.11.2. Random forests and other randomized tree ensembles > 1.11.2.7. Fitting additional trees; 1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking > 1.11.1. Gradient-boosted trees > 1.11.1.2. GradientBoostingClassifier and GradientBoostingRegressor > 1.11.1.2.1. Fitting additional weak-learners; 1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking > 1.11.1. Gradient-boosted trees > 1.11.1.2. GradientBoostingClassifier and GradientBoostingRegressor > 1.11.1.2.2. Controlling the tree size; 1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking > 1.11.2. Random forests and other randomized tree ensembles > 1.11.2.1. Random Forests; 1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking > 1.11.1. Gradient-boosted trees > 1.11.1.2. GradientBoostingClassifier and GradientBoostingRegressor > 1.11.1.2.2. Controlling the tree size

### q006 (comparison): Which gradient boosting estimator is recommended when the dataset has a large number of classes?

- Answer lives in: 1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking > 1.11.1. Gradient-boosted trees > 1.11.1.2. GradientBoostingClassifier and GradientBoostingRegressor
- Why it may have happened: the right page (modules_ensemble.html) is among header_hybrid_rerank's top 5; header_hybrid had the answer at rank 1, header_hybrid_rerank at rank 5
- header_hybrid top 5: 1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking > 1.11.1. Gradient-boosted trees > 1.11.1.2. GradientBoostingClassifier and GradientBoostingRegressor; 1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking > 1.11.1. Gradient-boosted trees > 1.11.1.2. GradientBoostingClassifier and GradientBoostingRegressor > 1.11.1.2.3. Mathematical formulation; 1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking > 1.11.1. Gradient-boosted trees > 1.11.1.2. GradientBoostingClassifier and GradientBoostingRegressor; 1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking > 1.11.1. Gradient-boosted trees > 1.11.1.1. Histogram-Based Gradient Boosting > 1.11.1.1.8. Why it’s faster; 1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking > 1.11.1. Gradient-boosted trees > 1.11.1.2. GradientBoostingClassifier and GradientBoostingRegressor > 1.11.1.2.5. Shrinkage via learning rate
- header_hybrid_rerank top 5: 1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking > 1.11.1. Gradient-boosted trees > 1.11.1.1. Histogram-Based Gradient Boosting; 1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking > 1.11.1. Gradient-boosted trees > 1.11.1.1. Histogram-Based Gradient Boosting; 1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking > 1.11.1. Gradient-boosted trees; 1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking > 1.11.1. Gradient-boosted trees > 1.11.1.2. GradientBoostingClassifier and GradientBoostingRegressor; 1.11. Ensembles: Gradient boosting, random forests, bagging, voting, stacking > 1.11.1. Gradient-boosted trees > 1.11.1.2. GradientBoostingClassifier and GradientBoostingRegressor

### q011 (comparison): Which clustering algorithm has a MiniBatch variant that lets it handle very large datasets?

- Answer lives in: 2.3. Clustering > 2.3.1. Overview of clustering methods
- Why it may have happened: the right page (modules_clustering.html) is among header_hybrid_rerank's top 5; header_hybrid had the answer at rank 2, header_hybrid_rerank at rank 4
- header_hybrid top 5: 2.3. Clustering > 2.3.2. K-means > 2.3.2.2. Mini Batch K-Means; 2.3. Clustering > 2.3.1. Overview of clustering methods; 2.3. Clustering > 2.3.6. Hierarchical clustering > 2.3.6.1. Different linkage type: Ward, complete, average, and single linkage; 2.5. Decomposing signals in components (matrix factorization problems) > 2.5.4. Dictionary Learning > 2.5.4.3. Mini-batch dictionary learning; 2.3. Clustering > 2.3.6. Hierarchical clustering > 2.3.6.5. Bisecting K-Means
- header_hybrid_rerank top 5: 2.3. Clustering > 2.3.2. K-means > 2.3.2.2. Mini Batch K-Means; 2.5. Decomposing signals in components (matrix factorization problems) > 2.5.4. Dictionary Learning > 2.5.4.3. Mini-batch dictionary learning; 2.3. Clustering > 2.3.2. K-means > 2.3.2.2. Mini Batch K-Means; 2.3. Clustering > 2.3.1. Overview of clustering methods; 2.3. Clustering > 2.3.2. K-means > 2.3.2.2. Mini Batch K-Means

### q017 (concept): What happens inside cross-validation if I give a random forest an integer random_state?

- Answer lives in: 11. Common pitfalls and recommended practices > 11.3. Controlling randomness > 11.3.2. Common pitfalls and subtleties > 11.3.2.1. Estimators
- Why it may have happened: the right page (common_pitfalls.html) is among header_hybrid_rerank's top 5; header_hybrid had the answer at rank 1, header_hybrid_rerank at rank 6
- header_hybrid top 5: 11. Common pitfalls and recommended practices > 11.3. Controlling randomness > 11.3.2. Common pitfalls and subtleties > 11.3.2.1. Estimators; 3.1. Cross-validation: evaluating estimator performance > 3.1.3. A note on shuffling; 11. Common pitfalls and recommended practices > 11.3. Controlling randomness > 11.3.3. General recommendations > 11.3.3.2. Robustness of cross-validation results; 3.1. Cross-validation: evaluating estimator performance > 3.1.2. Cross validation iterators > 3.1.2.1. Cross-validation iterators for i.i.d. data > 3.1.2.1.5. Random permutations cross-validation a.k.a. Shuffle & Split; 11. Common pitfalls and recommended practices > 11.3. Controlling randomness > 11.3.1. Using None or RandomState instances, and repeated calls to fit and split > 11.3.1.1. Estimators
- header_hybrid_rerank top 5: 11. Common pitfalls and recommended practices > 11.3. Controlling randomness; 3.1. Cross-validation: evaluating estimator performance > 3.1.3. A note on shuffling; 11. Common pitfalls and recommended practices > 11.3. Controlling randomness > 11.3.2. Common pitfalls and subtleties > 11.3.2.1. Estimators; 11. Common pitfalls and recommended practices > 11.3. Controlling randomness > 11.3.3. General recommendations > 11.3.3.2. Robustness of cross-validation results; 11. Common pitfalls and recommended practices > 11.3. Controlling randomness > 11.3.3. General recommendations > 11.3.3.1. Getting reproducible results across multiple executions

## Missed by every variant (0)
