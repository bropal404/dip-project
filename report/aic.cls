%% aic.cls -- LOCAL STAND-IN for the "Artificial Intelligence Confluence" (KF Publishers) class,
%% adapted for a course project report: the journal header is replaced by \course{...} and
%% \reportdate{...}; the journal metadata commands are kept (and ignored) so template.tex still compiles.
%% The official aic.cls was not available, so this file implements every command used by
%% template.tex (journal metadata, \aicauthor, \affiliation, \correspondence, \runningauthor,
%% \articletype, \subjectarea) plus abstract, keywords and highlights, on top of article.cls.
%% If you obtain the official class, replace this file with it; the .tex should compile unchanged.
\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{aic}[2026/12/02 local stand-in for the AIC journal class]

\newif\if@aicreview \@aicreviewfalse
\DeclareOption{review}{\@aicreviewtrue}
\DeclareOption*{\PassOptionsToClass{\CurrentOption}{article}}
\ProcessOptions\relax
\LoadClass[10pt,a4paper]{article}

\RequirePackage[T1]{fontenc}
\RequirePackage{lmodern}
\RequirePackage{microtype}
\RequirePackage[a4paper,top=24mm,bottom=24mm,left=20mm,right=20mm,headheight=14pt]{geometry}
\RequirePackage{amsmath,amssymb}
\RequirePackage{graphicx}
\RequirePackage{booktabs}
\RequirePackage{array}
\RequirePackage{xcolor}
\RequirePackage{caption}
\RequirePackage{subcaption}
\RequirePackage{enumitem}
\RequirePackage{fancyhdr}
\RequirePackage{titlesec}
\RequirePackage[numbers,sort&compress]{natbib}
\RequirePackage[colorlinks=true,linkcolor=aicblue,citecolor=aicblue,urlcolor=aicblue]{hyperref}
\if@aicreview \RequirePackage{lineno}\linenumbers \fi

\definecolor{aicblue}{RGB}{0,70,127}
\definecolor{aicgrey}{RGB}{235,240,245}

%% ---------------- journal metadata (stored; printed in the header block)
\def\aic@volume{X}\def\aic@issue{X}\def\aic@issuedate{Month Year}
\def\aic@firstpage{1}\def\aic@cyear{\the\year}
\def\aic@received{}\def\aic@accepted{}\def\aic@published{}\def\aic@doi{}
\def\aic@articletype{ORIGINAL ARTICLE}\def\aic@subject{}
\def\aic@runningauthor{}\def\aic@corrname{}\def\aic@corrmail{}
\def\aic@keywords{}
\newcommand{\volume}[1]{\def\aic@volume{#1}}
\newcommand{\issue}[1]{\def\aic@issue{#1}}
\newcommand{\issuedate}[1]{\def\aic@issuedate{#1}}
\newcommand{\firstpage}[1]{\def\aic@firstpage{#1}\setcounter{page}{#1}}
\newcommand{\copyrightyear}[1]{\def\aic@cyear{#1}}
\newcommand{\received}[1]{\def\aic@received{#1}}
\newcommand{\accepted}[1]{\def\aic@accepted{#1}}
\newcommand{\published}[1]{\def\aic@published{#1}}
\newcommand{\doi}[1]{\def\aic@doi{#1}}
\newcommand{\articletype}[1]{\def\aic@articletype{#1}}
\newcommand{\subjectarea}[1]{\def\aic@subject{#1}}
\newcommand{\runningauthor}[1]{\def\aic@runningauthor{#1}}
\newcommand{\correspondence}[2]{\def\aic@corrname{#1}\def\aic@corrmail{#2}}
\newcommand{\keywords}[1]{\def\aic@keywords{#1}}
\def\aic@course{}\def\aic@date{}
\newcommand{\course}[1]{\def\aic@course{#1}}
\newcommand{\reportdate}[1]{\def\aic@date{#1}}

%% ---------------- authors and affiliations
\def\aic@authors{}\newif\if@aicfirstauthor \@aicfirstauthortrue
\newcommand{\aicauthor}[2][]{%
  \if@aicfirstauthor\@aicfirstauthorfalse\else\g@addto@macro\aic@authors{, }\fi
  \g@addto@macro\aic@authors{#2\textsuperscript{#1}}}
\def\aic@affils{}
\newcommand{\affiliation}[2][]{%
  \g@addto@macro\aic@affils{\par\textsuperscript{#1}\,#2}}

%% ---------------- abstract, highlights
\RequirePackage{tcolorbox}
\renewenvironment{abstract}{%
  \par\medskip
  \begin{tcolorbox}[colback=aicgrey,colframe=aicgrey,arc=0pt,boxrule=0pt,left=6pt,right=6pt]%
  \setlength{\parindent}{0pt}%
  {\color{aicblue}\bfseries\sffamily Abstract}\par\smallskip\small}%
  {\par\ifx\aic@keywords\@empty\else\medskip\noindent
   {\color{aicblue}\bfseries\sffamily Keywords:} \aic@keywords\fi
   \end{tcolorbox}\par\medskip}
\newenvironment{highlights}{%
  \par\noindent{\color{aicblue}\bfseries\sffamily Highlights}\par\smallskip
  \begin{itemize}[leftmargin=1.4em,itemsep=1pt,topsep=1pt]\small}%
  {\end{itemize}\par\medskip}

%% ---------------- title block
\renewcommand{\maketitle}{%
  \thispagestyle{aicfirst}%
  \noindent{\sffamily\small\color{aicblue}\bfseries \aic@articletype
    \ifx\aic@subject\@empty\else\hfill\mdseries \aic@subject\fi}\par
  \noindent\textcolor{aicblue}{\rule{\linewidth}{1pt}}\par\medskip
  \noindent{\LARGE\bfseries\sffamily\raggedright \@title\par}\medskip
  \noindent{\large\aic@authors\par}\smallskip
  \noindent{\footnotesize\itshape \aic@affils\par}\smallskip
  \ifx\aic@course\@empty\else\noindent{\footnotesize \aic@course\par}\fi
  \ifx\aic@date\@empty\else\noindent{\footnotesize \aic@date\par}\fi
  \medskip}

%% ---------------- headers, sections, captions
\fancypagestyle{aicfirst}{\fancyhf{}%
  \fancyhead[L]{}%
  \fancyfoot[C]{\footnotesize\thepage}\renewcommand{\headrulewidth}{0.4pt}}
\pagestyle{fancy}\fancyhf{}
\fancyhead[L]{\footnotesize\sffamily\aic@runningauthor}
\fancyhead[R]{\footnotesize\sffamily Adaptive DCT-based image compression}
\fancyfoot[C]{\footnotesize\thepage}
\titleformat{\section}{\large\bfseries\sffamily\color{aicblue}}{\thesection}{0.6em}{}
\titleformat{\subsection}{\normalsize\bfseries\sffamily}{\thesubsection}{0.6em}{}
\titleformat{\subsubsection}{\normalsize\itshape\sffamily}{\thesubsubsection}{0.6em}{}
\captionsetup{font=small,labelfont={bf,sf,color=aicblue},labelsep=period}
\setlength{\parskip}{2pt}
\endinput
