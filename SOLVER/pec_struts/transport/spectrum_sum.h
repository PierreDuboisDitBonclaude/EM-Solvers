// Column-major point and direction arrays. a and b are the six real/imaginary E,H columns.
STRUT_FN void spectrum_point(int i,int n,int m,const double* x,const double* d,const double* a,const double* b,
                             double k,double* re,double* im) {
    double sr[6]={},si[6]={};
    for(int q=0;q<m;++q) {
        double angle=-k*(x[i]*d[q]+x[n+i]*d[m+q]+x[2*n+i]*d[2*m+q]);
        double c=cos(angle),s=sin(angle);
        for(int j=0;j<6;++j) {
            double ar=a[q+j*m],ai=b[q+j*m];
            sr[j]+=c*ar-s*ai;si[j]+=s*ar+c*ai;
        }
    }
    for(int j=0;j<6;++j) {re[i+j*n]=sr[j];im[i+j*n]=si[j];}
}
