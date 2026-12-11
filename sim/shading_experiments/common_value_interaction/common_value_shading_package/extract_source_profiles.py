"""Generate source_lab_data.csv from the authors' original Data.csv.
Usage: python extract_source_profiles.py /path/to/inverse_experimental_markets-main/data/Data.csv
"""
import pathlib,sys,pandas as pd
src=pathlib.Path(sys.argv[1]);out=pathlib.Path(__file__).resolve().parent/'source_lab_data.csv'
d=pd.read_csv(src)
p=d[d['round'].eq(1)].drop_duplicates(['treatment','game','id'])[['treatment','game','side','valuation']]
p.to_csv(out,index=False)
print('wrote',out,len(p),'valuation rows')
