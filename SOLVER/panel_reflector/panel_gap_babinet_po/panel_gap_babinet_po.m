function [j_fill,j_dual]=panel_gap_babinet_po(n,E,H,eta)
% Original illumination on the missing metal (S); dual illumination (B).
% (E1,eta*H1)=(eta*H2,-E2). Radiation B=Gamma*d cross F(j_dual).
j_fill=2*cross(n,H,2);
j_dual=(2/eta)*cross(n,E,2);
end
