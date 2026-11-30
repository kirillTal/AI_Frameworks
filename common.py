from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold, GridSearchCV
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

SEED = 42
REG_SAMPLE = 6000
ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
RESULTS = ROOT / 'results'
CAR_COLS = ['buying','maint','doors','persons','lug_boot','safety','class']
ORDER = [['low','med','high','vhigh'], ['low','med','high','vhigh'], ['2','3','4','5more'], ['2','4','more'], ['small','med','big'], ['low','med','high']]

def get_file(filename, url, member):
    DATA.mkdir(exist_ok=True)
    path = DATA / filename
    if not path.exists():
        archive = DATA / (filename + '.zip')
        if not archive.exists():
            print('Загрузка UCI:', filename)
            urlretrieve(url, archive)
        with ZipFile(archive) as z:
            names = [n for n in z.namelist() if n.split('/')[-1].lower() == member.lower()]
            if not names:
                raise ValueError(f'Не найден {member} внутри {archive}. Содержимое: {z.namelist()[:10]}')
            path.write_bytes(z.read(names[0]))
    return path

def load_data():
    car = pd.read_csv(get_file('car.data','https://archive.ics.uci.edu/static/public/19/car+evaluation.zip','car.data'), header=None, names=CAR_COLS, dtype=str)
    fb = pd.read_csv(get_file('facebook.csv','https://archive.ics.uci.edu/static/public/363/facebook+comment+volume+dataset.zip','Features_Variant_1.csv'), header=None)
    assert car.shape == (1728, 7), car.shape
    assert fb.shape[1] == 54, fb.shape
    fb.columns = [f'f{i}' for i in range(1,54)] + ['comments']
    print('Исходные размеры:', car.shape, fb.shape)
    print('Пропуски:', car.isna().sum().sum(), fb.isna().sum().sum())
    # Используем одну фиксированную выборку для всех моделей, без смешивания вариантов.
    fb = fb.drop_duplicates().sample(n=min(REG_SAMPLE, len(fb.drop_duplicates())), random_state=SEED)
    Xc, yc = car.drop(columns='class'), car['class']
    Xr, yr = fb.drop(columns='comments'), fb['comments']
    c = train_test_split(Xc, yc, test_size=.2, random_state=SEED, stratify=yc)
    r = train_test_split(Xr, yr, test_size=.2, random_state=SEED)
    return c, r

def signed_log(X):
    X = np.asarray(X, dtype=float)
    return np.sign(X) * np.log1p(np.abs(X))

def encoder(kind):
    if kind == 'onehot':
        return OneHotEncoder(handle_unknown='ignore', sparse_output=False)
    if kind == 'ordinal':
        return OrdinalEncoder(categories=ORDER, handle_unknown='use_encoded_value', unknown_value=-1)
    if kind == 'scale':
        return StandardScaler()
    if kind == 'logscale':
        return Pipeline([('log', FunctionTransformer(signed_log)), ('scale', StandardScaler())])
    return 'passthrough'

def pipe(model, kind):
    return Pipeline([('prep', encoder(kind)), ('model', model)])

def cv(task):
    if task == 'classification':
        return StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    return KFold(n_splits=3, shuffle=True, random_state=SEED)

def tune(model, split, task, kinds, params):
    X, _, y, _ = split
    grids = [dict({'prep':[encoder(k)]}, **{'model__'+p:v for p,v in params.items()}) for k in kinds]
    search = GridSearchCV(pipe(model,kinds[0]), grids, cv=cv(task), scoring='f1_macro' if task=='classification' else 'neg_mean_absolute_error', n_jobs=1, error_score='raise')
    search.fit(X,y)
    frame = pd.DataFrame(search.cv_results_)
    frame['prep'] = frame['param_prep'].map(lambda p: p if isinstance(p,str) else ('signed log + scale' if isinstance(p,Pipeline) else type(p).__name__))
    frame['score'] = frame['mean_test_score'] * (1 if task=='classification' else -1)
    return search, frame[['prep','params','score','rank_test_score']].sort_values('rank_test_score')

def metrics(model, split, task):
    _, X, _, y = split
    p = model.predict(X)
    if task=='classification':
        return {'accuracy':accuracy_score(y,p), 'f1_macro':f1_score(y,p,average='macro',zero_division=0)}
    return {'mae':mean_absolute_error(y,p), 'rmse':np.sqrt(mean_squared_error(y,p)), 'r2':r2_score(y,p)}

class OwnPipeline:
    # Простая связка предобработки и собственной модели, без требований sklearn к API.
    def __init__(self, prep, model):
        self.prep, self.model = prep, model

    def fit(self, X, y):
        values = X if isinstance(self.prep,str) else self.prep.fit_transform(X)
        self.model.fit(values,y)
        return self

    def predict(self, X):
        values = X if isinstance(self.prep,str) else self.prep.transform(X)
        return self.model.predict(values)

def fit(model, split, kind):
    X, _, y, _ = split
    if isinstance(model, BaseEstimator):
        return pipe(model,kind).fit(X,y)
    return OwnPipeline(encoder(kind),model).fit(X,y)

def custom_improved(model_cls, search, split):
    from sklearn.base import clone
    prep = search.best_estimator_.named_steps['prep']
    pars = {k[7:]:v for k,v in search.best_params_.items() if k.startswith('model__')}
    model = model_cls(**pars)
    return OwnPipeline(prep if isinstance(prep,str) else clone(prep),model).fit(split[0],split[2])

def record(rows, task, version, model, split):
    rows.append(dict(task=task, version=version, **metrics(model,split,task)))

def report(rows, number):
    df=pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / f'lab{number}.csv', index=False)
    return df

def conclusions(df):
    for task, metric in [('classification','f1_macro'),('regression','mae')]:
        d=df[df.task==task].set_index('version')[metric]
        for a,b in [('sklearn baseline','sklearn improved'),('sklearn baseline','own baseline'),('sklearn improved','own improved'),('own baseline','own improved')]:
            delta=(d[b]-d[a])*(1 if task=='classification' else -1)
            text='лучше' if delta>1e-9 else ('хуже' if delta < -1e-9 else 'одинаково')
            print(f'{task}: {b} относительно {a}: {text}; {metric}: {d[a]:.4f} → {d[b]:.4f}')
