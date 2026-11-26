References
==========

Finite elements for eddy currents
---------------------------------

.. [BiroPreis1989] O. Biro, K. Preis, "On the use of the magnetic vector potential in the finite element analysis of
   three-dimensional eddy currents", IEEE Transactions on Magnetics 25(4), 3145-3159 (1989).
.. [Biro1999] O. Biro, "Edge element formulations of eddy current problems", Computer Methods in Applied Mechanics and
   Engineering 169, 391-405 (1999).
.. [Nedelec1980] J.-C. Nedelec, "Mixed finite elements in R3", Numerische Mathematik 35, 315-341 (1980): the edge
   (curl-conforming) elements of ``Elem8``.
.. [Bossavit1998] A. Bossavit, *Computational Electromagnetism: Variational Formulations, Complementarity, Edge
   Elements*, Academic Press (1998).
.. [AlbaneseRubinacci1988] R. Albanese, G. Rubinacci, "Integral formulation for 3D eddy-current computation using
   edge elements", IEE Proceedings A 135(7), 457-462 (1988): the tree-cotree gauge of edge elements.
.. [MangesCendes1995] J. B. Manges, Z. J. Cendes, "A generalized tree-cotree gauge for magnetic field computation",
   IEEE Transactions on Magnetics 31(3), 1342-1347 (1995).
.. [Meunier2008] G. Meunier (ed.), *The Finite Element Method for Electromagnetic Modeling*, ISTE / Wiley (2008):
   potential formulations, stranded and massive conductors, circuit coupling.
.. [MAPDLTheory2024] *Mechanical APDL Theory Reference*, Release 2024 R2, section 5.4 "Stranded Coil Analyses"
   (A-VOLT-EMF formulation: coil volume, symmetry factor, time-integrated variant).

T-phi formulation
---------------------------------------

.. [SimkinTrowbridge1979] J. Simkin, C. W. Trowbridge, "On the use of the total scalar potential in the numerical
   solution of field problems in electromagnetics", International Journal for Numerical Methods in Engineering 14,
   423-440 (1979): total and reduced scalar potentials (``Elem12``).
.. [Mayergoyz1987] I. D. Mayergoyz, M. V. K. Chari, J. D'Angelo, "A new scalar potential formulation for
   three-dimensional magnetostatic problems", IEEE Transactions on Magnetics 23(6), 3889-3894 (1987): the cancellation
   error of the reduced potential.
.. [Geuzaine2024] C. Geuzaine, "Introduction to Numerical Methods: Finite Element Formulations for High-Temperature
   Superconductors", 4th International School on Numerical Modelling for Applied Superconductivity, Barcelona, 2024.
.. [Carpenter1977] C. J. Carpenter, "Comparison of alternative formulations of 3-dimensional magnetic-field and
   eddy-current problems at power frequencies", Proceedings of the IEE 124(11), 1026-1034 (1977): the T-Omega (T-phi)
   decomposition.
.. [Kuczmann2009] M. Kuczmann, "Potential Formulations in Magnetics Applying the Finite Element Method", lecture notes,
   Szechenyi Istvan University, Gyor, 2009.

.. [Dular2020] J. Dular, C. Geuzaine, B. Vanderheyden, "Finite-element formulations for systems with high-temperature
   superconductors", IEEE Transactions on Applied Superconductivity 30(3), 8200113 (2020): h-phi and a-v
   formulations compared (``Elem12``).
.. [Arsenault2021] A. Arsenault, F. Sirois, F. Grilli, "Implementation of the H-phi formulation in COMSOL Multiphysics
   for simulating the magnetization of bulk superconductors and comparison with the H-formulation", IEEE Transactions
   on Applied Superconductivity 31(2), 6800111 (2021).
.. [Arsenault2021b] A. Arsenault, B. de Sousa Alves, F. Sirois, "COMSOL implementation of the H-phi-formulation with
   thin cuts for modeling superconductors with transport currents", IEEE Transactions on Applied Superconductivity
   31(6), 6900109 (2021).
.. [Lahtinen2015] V. Lahtinen, A. Stenvall, F. Sirois, M. Pellikka, "A finite element simulation tool for predicting
   hysteresis losses in superconductors using an H-oriented formulation with cohomology basis functions", Journal of
   Superconductivity and Novel Magnetism 28, 2345-2354 (2015).

Time integration and nonlinear solution
---------------------------------------

.. [Hughes2000] T. J. R. Hughes, *The Finite Element Method: Linear Static and Dynamic Finite Element Analysis*,
   Dover (2000): the theta method and the Newmark family for first- and second-order systems.
.. [CrankNicolson1947] J. Crank, P. Nicolson, "A practical method for numerical evaluation of solutions of partial
   differential equations of the heat-conduction type", Proceedings of the Cambridge Philosophical Society 43(1),
   50-67 (1947).
.. [Newmark1959] N. M. Newmark, "A method of computation for structural dynamics", Journal of the Engineering
   Mechanics Division (ASCE) 85(EM3), 67-94 (1959).
.. [DennisSchnabel1996] J. E. Dennis, R. B. Schnabel, *Numerical Methods for Unconstrained Optimization and Nonlinear
   Equations*, SIAM, Classics in Applied Mathematics 16 (1996): Newton's method with line search.

Linear solvers and software
---------------------------

.. [Anderson2021] R. Anderson et al., "MFEM: a modular finite element methods library", Computers & Mathematics with
   Applications 81, 42-74 (2021); https://mfem.org.
.. [Falgout2002] R. D. Falgout, U. M. Yang, "hypre: a library of high performance preconditioners", in *Computational
   Science - ICCS 2002*, LNCS 2331, 632-641, Springer (2002); https://github.com/hypre-space/hypre.
.. [KolevVassilevski2009] T. V. Kolev, P. S. Vassilevski, "Parallel auxiliary space AMG for H(curl) problems", Journal
   of Computational Mathematics 27(5), 604-623 (2009): AMS.

.. [KarypisKumar1998] G. Karypis, V. Kumar, "A fast and high quality multilevel scheme for partitioning irregular
   graphs", SIAM Journal on Scientific Computing 20(1), 359-392 (1998): METIS.
.. [SaadSchultz1986] Y. Saad, M. H. Schultz, "GMRES: a generalized minimal residual algorithm for solving
   nonsymmetric linear systems", SIAM Journal on Scientific and Statistical Computing 7(3), 856-869 (1986).
.. [HiptmairXu2007] R. Hiptmair, J. Xu, "Nodal auxiliary space preconditioning in H(curl) and H(div) spaces", SIAM
   Journal on Numerical Analysis 45(6), 2483-2509 (2007): the preconditioner of curl-curl systems (hypre AMS).

.. [Ahrens2005] J. Ahrens, B. Geveci, C. Law, "ParaView: an end-user tool for large data visualization", in *The
   Visualization Handbook*, Elsevier (2005); https://www.paraview.org/.

