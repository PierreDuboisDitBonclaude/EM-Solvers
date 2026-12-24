function j=panel_po(normal,H)
% Electric PO surface current on the chosen, illuminated side of a PEC.
j=2*cross(normal,H,2);
end
