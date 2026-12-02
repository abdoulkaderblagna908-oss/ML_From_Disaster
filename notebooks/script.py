from sklearn.base import BaseEstimator, TransformerMixin
import re

def feature_extraction(df):
    # Extraction des titres et normalisation
    df['Titles'] = df['Name'].apply(lambda x: re.split(r'[.,]', str(x))[1].strip())
    title_mapping = {
        'Ms': 'Miss',
        'Mlle': 'Miss',
        'Mme': 'Mrs'
    }

    
    df['Titles'] = df['Titles'].replace(title_mapping)
    titles_counts = df['Titles'].value_counts()
    df['Titles'] = df['Titles'].replace(titles_counts[titles_counts<10].index, 'Rare')

    # Catégorisation des tickets et normalisation
    df['TicketCategory'] = df['Ticket'].apply(lambda x: 'numeric' if str(x).isdigit() else str(x).split()[0])
    ticket_mapping = {
        # A
        'A/5': 'A5',
        'A/5.': 'A5',
        'A./5.': 'A5',
        'A.5.': 'A5',
    
        'A/4.': 'A4',
        'A/4': 'A4',
    
        # CA
        'C.A.': 'CA',
        'CA': 'CA',
        'CA.': 'CA',
    
        # SC
        'SC/Paris': 'SC',
        'SC/PARIS': 'SC',
        'SC': 'SC',
        'S.C./PARIS': 'SC',
    
        # SCA
        'S.C./A.4.': 'SCA',
    
        # SOTON
        'SOTON/OQ': 'SOTON',
        'SOTON/O.Q.': 'SOTON',
        'SOTON/O': 'SOTON',
        'SOTON/O2': 'SOTON',
    
        # W
        'W./C.': 'WC',
        'W/C': 'WC',
    
        # WE
        'W.E.P.': 'WEP',
        'WE/P': 'WEP',
    
        # SW
        'SW/PP': 'SWPP',
        'S.W./PP': 'SWPP',
    
        # SO
        'S.O./P.P.': 'SOPP',
        'S.O.P.': 'SOPP',
    
        # FC
        'F.C.': 'FC',
        'F.C.C.': 'FC',
    
        # Autres
        'numeric': 'NUMERIC',
        'PC': 'PC',
        'PP': 'PP',
        'P/PP': 'PP',
        'S.P.': 'SP',
        'S.O.C.': 'SOC',
        'SO/C': 'SOC',
        'STON/O2.': 'STON',
        'STON/O': 'STON',
        'Fa': 'FA',
        'LINE': 'LINE',
        'SCO/W': 'SCOW',
        'SC/AH': 'SCAH',
        'A/S': 'AS',
        'F.C.C.': 'FC',
        'C': 'C',
        'C.A./SOTON': 'CASOTON'
    }
    df['TicketCategory'] = df['TicketCategory'].replace(ticket_mapping)
    ticket_counts = df['TicketCategory'].value_counts()
    df['TicketCategory'] = df['TicketCategory'].replace(ticket_counts[ticket_counts<10].index, 'Rare')

    # Autres extraction de caractéristiques
    df['FamilySize'] = df['SibSp'] + df['Parch'] + 1

    df['IsAlone'] = (df['FamilySize'] == 1).astype(int)
    
    df['HasCabin'] = df['Cabin'].notna().astype(int)
    
    df['Deck'] = df['Cabin'].str[0]
    
    df['FarePerPerson'] = df['Fare'] / df['FamilySize']

    # Exclusion de colonnes
    columns_to_exclude = ['Name', 'Ticket', 'Cabin', 'SibSp', 'Parch', 'Cabin', 'PassengerId']
    df.drop(columns=columns_to_exclude, inplace=True)

    # Correction ulterieure
    df['TicketCategory'] = df['TicketCategory'].replace(('WC', 'SC'), 'WSC')
    deck_counts = df['Deck'].value_counts()
    df['Deck'] = df['Deck'].replace(deck_counts[deck_counts<10].index, 'Rare')
    
class FeatureExtractor(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()
        feature_extraction(X)
        return X