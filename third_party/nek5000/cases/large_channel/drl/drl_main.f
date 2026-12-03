c==============================================
c DRL subroutines for capusling everying 
c Those are inherented from OPPO control implementation 
c Yuning Wang 
c==============================================


c----------------------------------------------
        subroutine DRL_main
c=============================================
c       Define variable
c=============================================
        implicit none 
        include "SIZE"
        include "INPUT"
        include "TSTEP"
        include 'DRL'
        include 'PARALLEL' ! Communications
        include 'mpif.h'
        logical, save :: evolving = .false.
        integer, save :: i_evolv
        integer, save :: drl_step
        integer ndrl,nst,it
        character*5 request 
        integer parent_comm,ierr,my_nid
        integer MASTER,ierror
        logical drl_check_d
        logical rs_done
c=============================================
c       Function
c=============================================
        
        ! Reset the restart state
        call drl_if_restart(drl_check_d,2) ! ==> False

        !----------------------
        ! SET-UP DRL_COMM (MUST)
        !----------------------
        if (ISTEP.eq.0) then 
        
        drl_step = UPARAM(1)
        if (NID.eq.0) print *, "[NEK] DRL STEP",drl_step

        MASTER=0        ! We always set Python RANK=0
        CALL MPI_INTERCOMM_CREATE(iglobalcomm, 0, MPI_COMM_WORLD, 
     $                          MASTER, 99, DRL_COMM, IERROR)
        if (NID.eq.0) print *, "[NEK] INTERCOMM ESTABLISHED!"
        
        !----------------------
        ! SET-UP DRL Information (MUST)
        !----------------------
        call drl_init
        
        else ! We will let Nek run 1 step without control 
        !----------------------
        ! RELOAD OF THE RESTART SET AFTER RSETS: one snapshot per step;
        ! requests are served again once the whole set is read
        !----------------------
        call drl_restart_reload(1,rs_done)
        if (.not.rs_done) goto 1999
        !----------------------
        ! INIFITY  MPI LOOP 
        !----------------------
        mpi_loop: do
          if (NID.eq.0) then 
            print *, "======== INTO MPI LOOP ============"
          endif 
          ! FORWARD : EVOLV
          if ((evolving).and.(i_evolv.ne.drl_step)) then
  !---------------------------
            i_evolv = i_evolv+1
  !---------------------------
          ! print *, "ISTEP",ISTEP

            if (NID.eq.0) then
              print *, '[NEK] IEVLOV:',i_evolv,'drl_step:',drl_step
            end if
            
            exit mpi_loop
  !---------------------------
          else
            ! If meets the update limit, stop evolving and refresh the counter
            evolving = .false.
            i_evolv = 1
          endif 
  
          !---------------------------
          ! Broadcast the request of the Python controller (Stable-Baselines3)
          !---------------------------
          if(NID.eq.0) then
          call MPI_RECV(request,5,MPI_CHARACTER,0,22,
     &              DRL_COMM,MPI_STATUS_IGNORE,ierr)
            print *, "============================="
            print *, "[NEK] RECV REQUEST: ",request
            print *, "============================="

            call MPI_BCAST(request,5,MPI_CHARACTER,
     &              0,iglobalcomm,ierr)
          
          else
            call MPI_BCAST(request,5,MPI_CHARACTER,
     &              0,iglobalcomm,ierr)
          endif ! NID.eq.0

!--------------------------------
          !---------------------------
          ! Execute based on Request
          !---------------------------
          select case (request)
            case ('STATE')
                  call drl_state
                  call nekgsync()
            case ('CNTRL')
                  call drl_action
                  call nekgsync()
            case ('TERMN')
                  call stop_simulation
                  call nekgsync()
            case ('RSETS')
                  call drl_if_restart(drl_check_d,1) ! 1==> .TRUE.
                  call drl_power_reset
                  call rzero(actions,LX1*LY1*LZ1*LELT)
                  call drl_restart_reload(0,rs_done)
                  call nekgsync()
                  if (NID.eq.0) print *, "[NEK] RESTART Time Evolution!"
                  exit mpi_loop
            case ('EVOLV')
                  evolving = .true.
                  exit mpi_loop
            case ('INTAL')
                  call nekgsync()
                  call drl_info_out
            case ('POWER')
                  call drl_power_out
          end select
          
          !----------------------------------------------------
        enddo mpi_loop

        call nekgsync()
        if (NID.eq.0) then 
          print *, "========OUT MPI LOOP!========"
        endif
!-----------------------------
        if (evolving) then 
        if (NID.eq.0) then 
          print *, "========INTO EVLOV!========="
        endif
        !! NOTE: In Simson implementation, it requires keeping calling the action subroutines to modify the B.C
        !! HOWEVER, in NEK, as we are using common block to store the actions, this is not required anymore 
        !! (as in the SIMSON coupling of Guastoni et al., 2023)
        ! call drl_action
        
        call drl_reward(i_evolv)
        call drl_power_sample(i_evolv)
        
        ! call moving_smooth_action(i_evolv,drl_step)

        endif 
!------------------------------
        endif ! If ISTEP.eq.0


1999    return 
        end subroutine DRL_main
c----------------------------------------------


c----------------------------------------------
      subroutine drl_restart_reload(ireq,ldone)
c=============================================
c Start of an episode from the restart files of the run folder.
c At start-up the checkpoint module of the KTH Toolbox reads the
c restart set (READCHKPT = yes), one snapshot per time step, the last
c one after the first request RSETS. At every later RSETS the set is
c read again in the same way, so that each episode starts from the
c restart field (time, velocity, pressure and the time-step history);
c the environment copies the field of the next episode into the run
c folder before it sends RSETS.
c   ireq = 0: request RSETS: start the reload with snapshot 1, unless
c             the start-up read is still running or READCHKPT = no
c   ireq = 1: every later call: read the next snapshot of a reload
c   ldone   : .true. when no reload is in progress
c=============================================
      implicit none
      include 'SIZE'
      include 'TSTEP'
      include 'INPUT'
      include 'PARALLEL'
      include 'FRAMELP'
      include 'CHKPTD'
      include 'CHKPTMSD'
      integer ireq, fnum, isnap
      logical ldone, ifreguol
      character*132 fname(chkptms_fmax)
      save isnap
      data isnap /0/
c=============================================
      if (ireq.eq.0) then
         isnap = 0
         if (chpt_ifrst.and.ISTEP.ge.(chkptms_nsnap-1)) isnap = 1
      elseif (isnap.gt.0) then
         isnap = isnap + 1
      endif

      if (isnap.gt.0) then
         ifreguol = IFREGUO
         IFREGUO = .false.
         call io_init
         call chkptms_set_name(fname, fnum, chpt_set_i, isnap)
         call chkptms_restart_read(fname, fnum)
         IFREGUO = ifreguol
         IF_FULL_PRES = .false.
         if (NID.eq.0) write(6,*) "[NEK] RESTART SNAPSHOT",isnap,
     $        " TIME",TIME
         if (isnap.ge.chkptms_nsnap) isnap = 0
      endif

      ldone = isnap.eq.0

      return
      end
c----------------------------------------------
c----------------------------------------------
        subroutine stop_simulation 
c=============================================
c       Define variable
c=============================================
        implicit none 
        include "SIZE"
        include "INPUT"
        include "TSTEP"
        include 'PARALLEL'
        include 'DRL'
        include 'mpif.h'
        character*5 termn, request
        integer parent_comm,ierr,my_nid
        parameter(termn="TERMN")
        logical is_exist
c=============================================
c       Function
c=============================================
        ! call mpi_comm_rank(MPI_COMM_WORLD,my_nid,ierr)
        ! call MPI_COMM_GET_PARENT(parent_comm,ierr)
  
        if(NID.eq.0) print *, "--------------STOP-----------------"
        if(NID.eq.0) print *, "[TERMN] !!!!! LAST STEP !!!!!"
        if(NID.eq.0) print *, "[TERMN] CKPT SAVED!"
        if(NID.eq.0) print *, "--------------STOP-----------------"
        
        ! THIS IS THE WAY TO Go! 
        if(NID.eq.0) print *, "[TERMN] DISCONNECT!"        
        call exitt0        
        end subroutine stop_simulation
c----------------------------------------------


c--------------------------------------------
      subroutine drl_chkpt_reset
c: Just Reset the checkpoints file and time steps when resuming the Simulation 
      include 'SIZE'
      include 'TOTAL'
      include 'mpif.h'
      include 'DRL'

      istep = 0
      drl_rwrt = .TRUE.
      if (NID.eq.0) then  
      print *, "============================"
      print *, "[NEK] Reset TIME LOOP and CHKPT!"
      print *, "============================"
      endif 
      call chkpt_main

      return
      end
c----------------------------------------------

c--------------------------------------------
      subroutine drl_if_restart(drl_check_i,status)
c: Just Reset the checkpoints file and time steps when resuming the Simulation 
      implicit none
      include 'SIZE'
      include 'PARALLEL'
      logical, save :: drl_check 
      integer status
      logical drl_check_i

      if (status.eq.0) then 
      goto 1001
      elseif (status.eq.1) then 
      drl_check = .TRUE. 
      elseif (status.eq.2) then 
      drl_check = .FALSE.
      endif 

      
1001  drl_check_i = drl_check
      if (NID.eq.0) print *, "DRL_STATE",drl_check,drl_check_i

      return
      end
c----------------------------------------------