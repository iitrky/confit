"""Convert the verified reference list (paper/refs.py, Springer style) to IEEE style bibitems."""
import re, sys
sys.path.insert(0, '..'); sys.path.insert(0, '.')
from refs import R
def auth(a):
    a = a.strip()
    if a == 'et al': return 'et al.'
    parts = a.split(' '); ini = parts[-1]; sur = ' '.join(parts[:-1])
    if not re.fullmatch(r"[A-Z]{1,4}", ini): return a
    return ' '.join(c + '.' for c in ini) + ' ' + sur
def authors(s):
    s = s.replace(' et al', ', et al')
    L = [auth(x) for x in s.split(',') if x.strip()]
    if L[-1] == 'et al.': return ', '.join(L[:-1]) + ' et al.'
    if len(L) == 1: return L[0]
    if len(L) == 2: return L[0] + ' and ' + L[1]
    return ', '.join(L[:-1]) + ', and ' + L[-1]
def tex(s): return s.replace('&', '\\&').replace('%', '\\%').replace('_', '\\_').replace('#', '\\#')
def ieee(k):
    s = R[k]; m = re.match(r'^(.*?) \((\d{4})\) (.*)$', s)
    au, yr, rest = m.groups(); doi = ''
    d = re.search(r' https://doi\.org/(\S+)$', rest)
    if d: doi = d.group(1); rest = rest[:d.start()].rstrip('.')
    url = re.search(r'(https?://\S+?)\.? Accessed (.*)$', rest)
    acc = ''
    if url: acc = f", accessed {url.group(2).rstrip('.')}. [Online]. Available: \\url{{{url.group(1)}}}"; rest = rest[:url.start()].rstrip('. ')
    # title is up to the first '. ' that is followed by a capital (journal) or 'In:'
    t = re.match(r'^(.*?[^A-Z])\. (In: .*|[A-Z].*)$', rest)
    title, src = (t.group(1), t.group(2)) if t else (rest, '')
    j = re.match(r'^(.*?) (\d+)(?:\(([^)]+)\))?:(.+)$', src)
    if src.startswith('In: '):
        out = f'{authors(au)}, ``{title},\'\' in {src[4:]}, {yr}'
    elif j and not src.startswith('Software'):
        jn, vol, no, pg = j.groups(); pg = pg.strip().rstrip('.')
        pp = f'pp. {pg}' if '–' in pg or '-' in pg else f'Art. no. {pg}'
        out = f'{authors(au)}, ``{title},\'\' \\textit{{{jn}}}, vol. {vol}' + (f', no. {no}' if no else '') + f', {pp}, {yr}'
    else:
        out = f'{authors(au)}, ``{title},\'\' {src.rstrip(".")}' + (', ' if src else '') + yr
    out += acc
    if doi: out += f', doi: {doi}'
    return tex(out).replace('\\\\url', '\\url').replace('\\_', '\\_') + '.'
if __name__ == '__main__':
    for k in R: print(k, '|', ieee(k))

JAB = {'Mech Syst Signal Process': 'Mech. Syst. Signal Process.', 'Reliab Eng Syst Saf': 'Reliab. Eng. Syst. Saf.', 'Eng Appl Artif Intell': 'Eng. Appl. Artif. Intell.',
       'IEEE Trans Ind Inform': 'IEEE Trans. Ind. Informat.', 'Appl Soft Comput': 'Appl. Soft Comput.', 'J Intell Manuf': 'J. Intell. Manuf.',
       'IEEE Trans Instrum Meas': 'IEEE Trans. Instrum. Meas.', 'Int J Comput Intell Syst': 'Int. J. Comput. Intell. Syst.', 'Nat Mach Intell': 'Nat. Mach. Intell.',
       'Inf Fusion': 'Inf. Fusion', 'J Am Stat Assoc': 'J. Amer. Statist. Assoc.', 'Found Trends Mach Learn': 'Found. Trends Mach. Learn.', 'Ann Stat': 'Ann. Statist.',
       'Inf Control': 'Inf. Control', 'IEEE Trans Syst Man Cybern': 'IEEE Trans. Syst., Man, Cybern.', 'IEEE Trans Fuzzy Syst': 'IEEE Trans. Fuzzy Syst.',
       'Inf Sci': 'Inf. Sci.', 'Neural Comput Appl': 'Neural Comput. Appl.', 'Int J Intell Syst Appl Eng': 'Int. J. Intell. Syst. Appl. Eng.',
       'Int J Adv Manuf Technol': 'Int. J. Adv. Manuf. Technol.', 'Neural Comput': 'Neural Comput.', 'J Mach Learn Res': 'J. Mach. Learn. Res.', 'J ACM': 'J. ACM',
       'Mach Learn': 'Mach. Learn.', 'IEEE Access': 'IEEE Access', 'Data': 'Data', 'Econometrica': 'Econometrica'}
OVR = {
 'anitha2027': "V. Anitha and M. Vanitha, ``Bio-inspired architecture for prediction of state of health and remaining useful life of battery in electric vehicles,'' \\textit{Comput. Chem. Eng.}, vol. 217, Art. no. 109973, 2027, doi: 10.1016/j.compchemeng.2026.109973.",
 'praveen2026': "M. Praveen and D. Samiappan, ``Adaptive fuzzy neural networks based autonomous robot navigation using environment partitioning and controller design,'' \\textit{J. Electr. Eng. Technol.}, vol. 21, no. 4, pp. 4003--4012, 2026, doi: 10.1007/s42835-026-02663-6.",
 'tenali2026': "R. K. Tenali, A. Potnuri, G. D. Kumar, G. Chethan Kumar, and M. Dharanesh, ``PrognosAI: AI-driven predictive maintenance system using time-series sensor data,'' in \\textit{Lecture Notes in Networks and Systems}, vol. 2023. Cham, Switzerland: Springer, 2026, pp. 604--618, doi: 10.1007/978-3-032-28594-2\\_47.",
 'kavitha2022': "S. Kavitha, N. S. Bhuvaneswari, R. Senthilkumar, and N. R. Shanker, ``Magnetoresistance sensor-based rotor fault detection in induction motor using non-decimated wavelet and streaming data,'' \\textit{Automatika}, vol. 63, no. 3, pp. 525--541, 2022, doi: 10.1080/00051144.2022.2052533.",
 'zadeh1975': "L. A. Zadeh, ``The concept of a linguistic variable and its application to approximate reasoning, Part I,'' \\textit{Inf. Sci.}, vol. 8, no. 3, pp. 199--249, 1975, doi: 10.1016/0020-0255(75)90036-5.",
 'takagi1985': "T. Takagi and M. Sugeno, ``Fuzzy identification of systems and its applications to modeling and control,'' \\textit{IEEE Trans. Syst., Man, Cybern.}, vol. SMC-15, no. 1, pp. 116--132, 1985, doi: 10.1109/TSMC.1985.6313399.",
 'wang2026': "S. Wang, Y. Vidal, and F. Pozo, ``Uncertainty-aware bearing remaining useful life prediction based on conformal prediction,'' in \\textit{Proc. Eur. Conf. Prognostics Health Manag. Soc. (PHME)}, 2026.",
 'khaled2026': "Q. Khaled, B. Mallak, U. Kaymak, and L. Genga, ``Explainable uncertainty quantification for wastewater treatment energy prediction via interval type-2 neuro-fuzzy system,'' in \\textit{Proc. Int. Conf. Inf. Process. Manag. Uncertainty Knowl.-Based Syst. (IPMU)}, ser. Commun. Comput. Inf. Sci., vol. 3020, 2026, pp. 392--406, doi: 10.1007/978-3-032-28997-1\\_28.",
 'javanmardi2023': "A. Javanmardi and E. H\\\"ullermeier, ``Conformal prediction intervals for remaining useful lifetime estimation,'' \\textit{Int. J. Prognostics Health Manag.}, vol. 14, no. 2, 2023, doi: 10.36001/ijphm.2023.v14i2.3417.",
 'noot2025': "J. P. Noot, M. Martin, and E. Birmel\\'e, ``LSTM and transformers based methods for remaining useful life prediction considering censored data,'' \\textit{Int. J. Prognostics Health Manag.}, vol. 16, no. 2, 2025, doi: 10.36001/IJPHM.2025.v16i2.4260.",
 'robinson2026': "C. Robinson, ``Remaining useful life estimation for aircraft engines with risk-aware prediction intervals via conformalized quantile regression,'' \\textit{Int. J. Prognostics Health Manag.}, vol. 17, no. 1, 2026, doi: 10.36001/IJPHM.2026.v17i1.4724.",
 'vovk2005': "V. Vovk, A. Gammerman, and G. Shafer, \\textit{Algorithmic Learning in a Random World}. New York, NY, USA: Springer, 2005, doi: 10.1007/b106715.",
 'mendel2017': "J. M. Mendel, \\textit{Uncertain Rule-Based Fuzzy Systems: Introduction and New Directions}, 2nd ed. Cham, Switzerland: Springer, 2017, doi: 10.1007/978-3-319-51370-6.",
 'code': "G. A. Dalton and A. Ramachandran, ``CONFIT: Risk controlled interval type 2 fuzzy prognostics,'' version 2.0.0, 2026. [Online]. Available: \\url{https://github.com/iitrky/confit}",
 'cmapss': "A. Saxena and K. Goebel, ``Turbofan engine degradation simulation data set,'' NASA Ames Prognostics Data Repository, Moffett Field, CA, USA, 2008. [Online]. Available: \\url{https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/}",
 'jax2018': "J. Bradbury \\textit{et al.}, ``JAX: Composable transformations of Python+NumPy programs,'' 2018. [Online]. Available: \\url{https://github.com/jax-ml/jax}",
 'babu2016': "G. S. Babu, P. Zhao, and X. L. Li, ``Deep convolutional neural network based regression approach for estimation of remaining useful life,'' in \\textit{Proc. Database Syst. Adv. Appl.}, 2016, pp. 214--228, doi: 10.1007/978-3-319-32025-0\\_14.",
 'papadopoulos2002': "H. Papadopoulos, K. Proedrou, V. Vovk, and A. Gammerman, ``Inductive confidence machines for regression,'' in \\textit{Proc. Eur. Conf. Mach. Learn. (ECML)}, 2002, pp. 345--356, doi: 10.1007/3-540-36755-1\\_29.",
 'gal2016': "Y. Gal and Z. Ghahramani, ``Dropout as a Bayesian approximation: Representing model uncertainty in deep learning,'' in \\textit{Proc. 33rd Int. Conf. Mach. Learn.}, 2016, pp. 1050--1059.",
 'bostrom2020': "H. Bostr\\\"om and U. Johansson, ``Mondrian conformal regressors,'' in \\textit{Proc. 9th Symp. Conformal Probabilistic Predict. Appl.}, 2020, pp. 114--133.",
 'pedregosa2011': "F. Pedregosa \\textit{et al.}, ``Scikit-learn: Machine learning in Python,'' \\textit{J. Mach. Learn. Res.}, vol. 12, pp. 2825--2830, 2011.",
}
def final(k):
    if k in OVR: return OVR[k]
    s = ieee(k)
    for a, b in sorted(JAB.items(), key=lambda x: -len(x[0])): s = s.replace('\\textit{' + a + '}', '\\textit{' + b + '}')
    s = re.sub(r"in (Proc|Advances|Int Conf)([^,]*?)(?:, pp (\d+–\d+))?, (\d{4})", lambda m: f"in \\textit{{{(m.group(1) + m.group(2)).replace('Proc ', 'Proc. ').replace('Int Conf', 'Int. Conf.').replace('IEEE Int Conf', 'IEEE Int. Conf.')}}}, {m.group(4)}" + (f", pp. {m.group(3)}" if m.group(3) else ''), s)
    return s.replace('–', '--')
